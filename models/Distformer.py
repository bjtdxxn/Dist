import torch
import torch.nn as nn
from layers.Embed import DataEmbedding_wo_pos
from layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from layers.Autoformer_EncDec import Encoder, Decoder, EncoderLayer, DecoderLayer, my_Layernorm, series_decomp
import torch.nn.functional as F
from layers.SelfAttention_Family import ProbAttention, AttentionLayer,FullAttention, AttentionLayer
from layers.Transformer_EncDec import ConvLayer

class Model(nn.Module):
    """
    Autoformer is the first method to achieve the series-wise connection,
    with inherent O(LlogL) complexity
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention

        # Decomp
        kernel_size = configs.moving_avg
        self.decomp = series_decomp(kernel_size)

        # Embedding
        # The series-wise connection inherently contains the sequential information.
        # Thus, we can discard the position embedding of transformers.
        self.enc_embedding = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                                  configs.dropout)
        self.dec_embedding = DataEmbedding_wo_pos(configs.dec_in, configs.d_model, configs.embed, configs.freq,
                                                  configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    moving_avg=configs.moving_avg,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model)
        )
        self.encoder1 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        ProbAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            [
                ConvLayer(
                    configs.d_model
                ) for l in range(configs.e_layers - 1)
            ] if configs.distil else None,
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.encoder2 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.aux_linear = nn.ModuleList([nn.Linear(configs.d_model, configs.dec_in) for _ in range(2)])
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(True, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False),
                        configs.d_model, configs.n_heads),
                    AutoCorrelationLayer(
                        AutoCorrelation(False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.c_out,
                    configs.d_ff,
                    moving_avg=configs.moving_avg,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.d_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        # 初始化解码器输入和嵌入
        mean = torch.mean(x_enc, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros([x_dec.shape[0], self.pred_len, x_dec.shape[2]], device=x_enc.device)
        seasonal_init, trend_init = self.decomp(x_enc)
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)

        # 编码过程
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        # 辅助编码器输出
        aux_outs = []
        for idx, aux_encoder in enumerate([self.encoder1, self.encoder2]):
            aux_out, _ = aux_encoder(enc_out, attn_mask=enc_self_mask)
            aux_out = self.aux_linear[idx](aux_out)
            aux_outs.append(aux_out)

        # 计算KL散度并获得权重
        ds_labels = self.downsample_labels(x_dec)

        kl_weights = []
        for aux_out in aux_outs:
            # 如果尺寸不匹配，调整aux_out以匹配ds_labels的时间维度
            if aux_out.shape[1] != ds_labels.shape[1]:
                aux_out = F.interpolate(aux_out.permute(0, 2, 1), size=ds_labels.shape[1], mode='linear',
                                        align_corners=False).permute(0, 2, 1)

            kl_loss = F.kl_div(
                F.log_softmax(aux_out, dim=-1),
                F.softmax(ds_labels, dim=-1),
                reduction="batchmean"
            )
            kl_weights.append(kl_loss)

        kl_weights = torch.softmax(torch.tensor(kl_weights, device=x_enc.device), dim=0)

        # 按权重调整辅助输出并对齐特征时间步
        weighted_aux_features = []
        for weight, aux_out in zip(kl_weights, aux_outs):
            aux_out_weighted = weight * aux_out
            # 对齐时间维度与enc_out一致
            if aux_out_weighted.shape[1] != enc_out.shape[1]:
                aux_out_weighted = F.interpolate(aux_out_weighted.permute(0, 2, 1), size=enc_out.shape[1],
                                                 mode='linear', align_corners=False).permute(0, 2, 1)
            weighted_aux_features.append(aux_out_weighted)

        # 融合特征
        fused_features = torch.cat([enc_out] + weighted_aux_features, dim=-1)

        # 解码
        dec_out = self.dec_embedding(seasonal_init, x_mark_dec)
        seasonal_part, trend_part = self.decoder(
            dec_out, fused_features, x_mask=dec_self_mask, cross_mask=dec_enc_mask, trend=trend_init
        )

        dec_out = trend_part + seasonal_part

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]

    def downsample_labels(self, labels):
        return F.avg_pool1d(labels.permute(0, 2, 1), kernel_size=2).permute(0, 2, 1)