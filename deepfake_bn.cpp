#include <hls_math.h>
#include "ap_int.h"

#define IMG_R 32
#define IMG_C 32
#define INPUT_CH 3
#define CONV_K 3
#define EPSILON 1e-5f

#define CONV1_OUT 32
#define CONV2_OUT 32
#define CONV3_OUT 64
#define CONV4_OUT 64
#define CONV5_OUT 128
#define CONV6_OUT 128
#define CONV7_OUT 256
#define CONV8_OUT 256

#define POOL1_R 16
#define POOL1_C 16
#define POOL2_R 8
#define POOL2_C 8
#define POOL3_R 4
#define POOL3_C 4
#define POOL4_R 2
#define POOL4_C 2

#define FLAT_SIZE 1024
#define OUTPUT_CLASSES 10

template<int CH>
static void load_bn_params(float *gamma_ptr,
                           float *beta_ptr,
                           float *mean_ptr,
                           float *var_ptr,
                           float gamma_buf[CH],
                           float beta_buf[CH],
                           float mean_buf[CH],
                           float var_buf[CH])
{
#pragma HLS INLINE
    for (int i = 0; i < CH; i++)
    {
#pragma HLS PIPELINE
        gamma_buf[i] = *gamma_ptr++;
        beta_buf[i]  = *beta_ptr++;
        mean_buf[i]  = *mean_ptr++;
        var_buf[i]   = *var_ptr++;
    }
}

template<int OUT_CH, int IN_CH>
static void load_conv_weights(float *weights_ptr,
                              float weights_buf[OUT_CH][IN_CH][CONV_K][CONV_K])
{
#pragma HLS INLINE
    for (int oc = 0; oc < OUT_CH; oc++)
    {
        for (int ic = 0; ic < IN_CH; ic++)
        {
            for (int kr = 0; kr < CONV_K; kr++)
            {
                for (int kc = 0; kc < CONV_K; kc++)
                {
#pragma HLS PIPELINE
                    weights_buf[oc][ic][kr][kc] = *weights_ptr++;
                }
            }
        }
    }
}

template<int OUT_CH, int IN_CH, int ROWS, int COLS>
static void conv_bn_relu(float in[IN_CH][ROWS][COLS],
                         float out[OUT_CH][ROWS][COLS],
                         float weights[OUT_CH][IN_CH][CONV_K][CONV_K],
                         float gamma_buf[OUT_CH],
                         float beta_buf[OUT_CH],
                         float mean_buf[OUT_CH],
                         float var_buf[OUT_CH])
{
#pragma HLS INLINE off
    for (int oc = 0; oc < OUT_CH; oc++)
    {
        for (int r = 0; r < ROWS; r++)
        {
            for (int c = 0; c < COLS; c++)
            {
#pragma HLS PIPELINE
                float acc = 0.f;
                for (int ic = 0; ic < IN_CH; ic++)
                {
                    for (int kr = 0; kr < CONV_K; kr++)
                    {
                        for (int kc = 0; kc < CONV_K; kc++)
                        {
                            int in_r = r + kr - 1;
                            int in_c = c + kc - 1;
                            if (in_r >= 0 && in_r < ROWS && in_c >= 0 && in_c < COLS)
                            {
                                acc += in[ic][in_r][in_c] * weights[oc][ic][kr][kc];
                            }
                        }
                    }
                }
                float norm = (acc - mean_buf[oc]) / hls::sqrtf(var_buf[oc] + EPSILON);
                norm = norm * gamma_buf[oc] + beta_buf[oc];
                out[oc][r][c] = (norm > 0.f) ? norm : 0.f;
            }
        }
    }
}

template<int CH, int IN_R, int IN_C>
static void maxpool2x2(float in[CH][IN_R][IN_C],
                       float out[CH][IN_R / 2][IN_C / 2])
{
#pragma HLS INLINE
    for (int ch = 0; ch < CH; ch++)
    {
        for (int r = 0; r < IN_R / 2; r++)
        {
            for (int c = 0; c < IN_C / 2; c++)
            {
#pragma HLS PIPELINE
                float max_val = in[ch][2 * r][2 * c];
                for (int kr = 0; kr < 2; kr++)
                {
                    for (int kc = 0; kc < 2; kc++)
                    {
                        float cand = in[ch][2 * r + kr][2 * c + kc];
                        max_val = (cand > max_val) ? cand : max_val;
                    }
                }
                out[ch][r][c] = max_val;
            }
        }
    }
}

extern "C" void deepfake_bn(
    float *conv1_w, float *bn1_gamma, float *bn1_beta, float *bn1_mean, float *bn1_var,
    float *conv2_w, float *bn2_gamma, float *bn2_beta, float *bn2_mean, float *bn2_var,
    float *conv3_w, float *bn3_gamma, float *bn3_beta, float *bn3_mean, float *bn3_var,
    float *conv4_w, float *bn4_gamma, float *bn4_beta, float *bn4_mean, float *bn4_var,
    float *conv5_w, float *bn5_gamma, float *bn5_beta, float *bn5_mean, float *bn5_var,
    float *conv6_w, float *bn6_gamma, float *bn6_beta, float *bn6_mean, float *bn6_var,
    float *conv7_w, float *bn7_gamma, float *bn7_beta, float *bn7_mean, float *bn7_var,
    float *conv8_w, float *bn8_gamma, float *bn8_beta, float *bn8_mean, float *bn8_var,
    float *fc_w, float *fc_bias,
    float *input_data,
    float *output_data)
{
#pragma HLS INTERFACE m_axi depth=1024 port=input_data offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv1_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv2_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv3_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv4_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv5_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv6_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv7_w offset=slave
#pragma HLS INTERFACE m_axi depth=1024 port=conv8_w offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn1_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn1_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn1_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn1_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn2_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn2_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn2_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn2_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn3_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn3_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn3_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn3_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn4_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn4_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn4_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn4_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn5_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn5_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn5_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn5_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn6_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn6_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn6_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn6_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn7_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn7_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn7_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn7_var offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn8_gamma offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn8_beta offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn8_mean offset=slave
#pragma HLS INTERFACE m_axi depth=256 port=bn8_var offset=slave
#pragma HLS INTERFACE m_axi depth=2048 port=fc_w offset=slave
#pragma HLS INTERFACE m_axi depth=32 port=fc_bias offset=slave
#pragma HLS INTERFACE m_axi depth=32 port=output_data offset=slave
#pragma HLS INTERFACE s_axilite port=return

    float input_buf[INPUT_CH][IMG_R][IMG_C];
#pragma HLS ARRAY_PARTITION variable=input_buf complete dim=1
    float conv1_out[CONV1_OUT][IMG_R][IMG_C];
    float conv2_out[CONV2_OUT][IMG_R][IMG_C];
    float pool1_out[CONV2_OUT][POOL1_R][POOL1_C];
    float conv3_out[CONV3_OUT][POOL1_R][POOL1_C];
    float conv4_out[CONV4_OUT][POOL1_R][POOL1_C];
    float pool2_out[CONV4_OUT][POOL2_R][POOL2_C];
    float conv5_out[CONV5_OUT][POOL2_R][POOL2_C];
    float conv6_out[CONV6_OUT][POOL2_R][POOL2_C];
    float pool3_out[CONV6_OUT][POOL3_R][POOL3_C];
    float conv7_out[CONV7_OUT][POOL3_R][POOL3_C];
    float conv8_out[CONV8_OUT][POOL3_R][POOL3_C];
    float pool4_out[CONV8_OUT][POOL4_R][POOL4_C];
    float flat_buf[FLAT_SIZE];
    float logits[OUTPUT_CLASSES];

    float conv1_w_buf[CONV1_OUT][INPUT_CH][CONV_K][CONV_K];
    float conv2_w_buf[CONV2_OUT][CONV1_OUT][CONV_K][CONV_K];
    float conv3_w_buf[CONV3_OUT][CONV2_OUT][CONV_K][CONV_K];
    float conv4_w_buf[CONV4_OUT][CONV3_OUT][CONV_K][CONV_K];
    float conv5_w_buf[CONV5_OUT][CONV4_OUT][CONV_K][CONV_K];
    float conv6_w_buf[CONV6_OUT][CONV5_OUT][CONV_K][CONV_K];
    float conv7_w_buf[CONV7_OUT][CONV6_OUT][CONV_K][CONV_K];
    float conv8_w_buf[CONV8_OUT][CONV7_OUT][CONV_K][CONV_K];

    float bn1_gamma_buf[CONV1_OUT], bn1_beta_buf[CONV1_OUT], bn1_mean_buf[CONV1_OUT], bn1_var_buf[CONV1_OUT];
    float bn2_gamma_buf[CONV2_OUT], bn2_beta_buf[CONV2_OUT], bn2_mean_buf[CONV2_OUT], bn2_var_buf[CONV2_OUT];
    float bn3_gamma_buf[CONV3_OUT], bn3_beta_buf[CONV3_OUT], bn3_mean_buf[CONV3_OUT], bn3_var_buf[CONV3_OUT];
    float bn4_gamma_buf[CONV4_OUT], bn4_beta_buf[CONV4_OUT], bn4_mean_buf[CONV4_OUT], bn4_var_buf[CONV4_OUT];
    float bn5_gamma_buf[CONV5_OUT], bn5_beta_buf[CONV5_OUT], bn5_mean_buf[CONV5_OUT], bn5_var_buf[CONV5_OUT];
    float bn6_gamma_buf[CONV6_OUT], bn6_beta_buf[CONV6_OUT], bn6_mean_buf[CONV6_OUT], bn6_var_buf[CONV6_OUT];
    float bn7_gamma_buf[CONV7_OUT], bn7_beta_buf[CONV7_OUT], bn7_mean_buf[CONV7_OUT], bn7_var_buf[CONV7_OUT];
    float bn8_gamma_buf[CONV8_OUT], bn8_beta_buf[CONV8_OUT], bn8_mean_buf[CONV8_OUT], bn8_var_buf[CONV8_OUT];

    load_conv_weights<CONV1_OUT, INPUT_CH>(conv1_w, conv1_w_buf);
    load_bn_params<CONV1_OUT>(bn1_gamma, bn1_beta, bn1_mean, bn1_var,
                              bn1_gamma_buf, bn1_beta_buf, bn1_mean_buf, bn1_var_buf);

    load_conv_weights<CONV2_OUT, CONV1_OUT>(conv2_w, conv2_w_buf);
    load_bn_params<CONV2_OUT>(bn2_gamma, bn2_beta, bn2_mean, bn2_var,
                              bn2_gamma_buf, bn2_beta_buf, bn2_mean_buf, bn2_var_buf);

    load_conv_weights<CONV3_OUT, CONV2_OUT>(conv3_w, conv3_w_buf);
    load_bn_params<CONV3_OUT>(bn3_gamma, bn3_beta, bn3_mean, bn3_var,
                              bn3_gamma_buf, bn3_beta_buf, bn3_mean_buf, bn3_var_buf);

    load_conv_weights<CONV4_OUT, CONV3_OUT>(conv4_w, conv4_w_buf);
    load_bn_params<CONV4_OUT>(bn4_gamma, bn4_beta, bn4_mean, bn4_var,
                              bn4_gamma_buf, bn4_beta_buf, bn4_mean_buf, bn4_var_buf);

    load_conv_weights<CONV5_OUT, CONV4_OUT>(conv5_w, conv5_w_buf);
    load_bn_params<CONV5_OUT>(bn5_gamma, bn5_beta, bn5_mean, bn5_var,
                              bn5_gamma_buf, bn5_beta_buf, bn5_mean_buf, bn5_var_buf);

    load_conv_weights<CONV6_OUT, CONV5_OUT>(conv6_w, conv6_w_buf);
    load_bn_params<CONV6_OUT>(bn6_gamma, bn6_beta, bn6_mean, bn6_var,
                              bn6_gamma_buf, bn6_beta_buf, bn6_mean_buf, bn6_var_buf);

    load_conv_weights<CONV7_OUT, CONV6_OUT>(conv7_w, conv7_w_buf);
    load_bn_params<CONV7_OUT>(bn7_gamma, bn7_beta, bn7_mean, bn7_var,
                              bn7_gamma_buf, bn7_beta_buf, bn7_mean_buf, bn7_var_buf);

    load_conv_weights<CONV8_OUT, CONV7_OUT>(conv8_w, conv8_w_buf);
    load_bn_params<CONV8_OUT>(bn8_gamma, bn8_beta, bn8_mean, bn8_var,
                              bn8_gamma_buf, bn8_beta_buf, bn8_mean_buf, bn8_var_buf);

    for (int r = 0; r < IMG_R; r++)
    {
        for (int c = 0; c < IMG_C; c++)
        {
            for (int ch = 0; ch < INPUT_CH; ch++)
            {
#pragma HLS PIPELINE
                input_buf[ch][r][c] = *input_data++;
            }
        }
    }

    conv_bn_relu<CONV1_OUT, INPUT_CH, IMG_R, IMG_C>(input_buf, conv1_out,
                                                    conv1_w_buf,
                                                    bn1_gamma_buf, bn1_beta_buf,
                                                    bn1_mean_buf, bn1_var_buf);
    conv_bn_relu<CONV2_OUT, CONV1_OUT, IMG_R, IMG_C>(conv1_out, conv2_out,
                                                     conv2_w_buf,
                                                     bn2_gamma_buf, bn2_beta_buf,
                                                     bn2_mean_buf, bn2_var_buf);
    maxpool2x2<CONV2_OUT, IMG_R, IMG_C>(conv2_out, pool1_out);

    conv_bn_relu<CONV3_OUT, CONV2_OUT, POOL1_R, POOL1_C>(pool1_out, conv3_out,
                                                         conv3_w_buf,
                                                         bn3_gamma_buf, bn3_beta_buf,
                                                         bn3_mean_buf, bn3_var_buf);
    conv_bn_relu<CONV4_OUT, CONV3_OUT, POOL1_R, POOL1_C>(conv3_out, conv4_out,
                                                         conv4_w_buf,
                                                         bn4_gamma_buf, bn4_beta_buf,
                                                         bn4_mean_buf, bn4_var_buf);
    maxpool2x2<CONV4_OUT, POOL1_R, POOL1_C>(conv4_out, pool2_out);

    conv_bn_relu<CONV5_OUT, CONV4_OUT, POOL2_R, POOL2_C>(pool2_out, conv5_out,
                                                         conv5_w_buf,
                                                         bn5_gamma_buf, bn5_beta_buf,
                                                         bn5_mean_buf, bn5_var_buf);
    conv_bn_relu<CONV6_OUT, CONV5_OUT, POOL2_R, POOL2_C>(conv5_out, conv6_out,
                                                         conv6_w_buf,
                                                         bn6_gamma_buf, bn6_beta_buf,
                                                         bn6_mean_buf, bn6_var_buf);
    maxpool2x2<CONV6_OUT, POOL2_R, POOL2_C>(conv6_out, pool3_out);

    conv_bn_relu<CONV7_OUT, CONV6_OUT, POOL3_R, POOL3_C>(pool3_out, conv7_out,
                                                         conv7_w_buf,
                                                         bn7_gamma_buf, bn7_beta_buf,
                                                         bn7_mean_buf, bn7_var_buf);
    conv_bn_relu<CONV8_OUT, CONV7_OUT, POOL3_R, POOL3_C>(conv7_out, conv8_out,
                                                         conv8_w_buf,
                                                         bn8_gamma_buf, bn8_beta_buf,
                                                         bn8_mean_buf, bn8_var_buf);
    maxpool2x2<CONV8_OUT, POOL3_R, POOL3_C>(conv8_out, pool4_out);

    int idx = 0;
    for (int r = 0; r < POOL4_R; r++)
    {
        for (int c = 0; c < POOL4_C; c++)
        {
            for (int ch = 0; ch < CONV8_OUT; ch++)
            {
#pragma HLS PIPELINE
                flat_buf[idx++] = pool4_out[ch][r][c];
            }
        }
    }

    float fc_w_buf[OUTPUT_CLASSES][FLAT_SIZE];
    float fc_bias_buf[OUTPUT_CLASSES];
    for (int oc = 0; oc < OUTPUT_CLASSES; oc++)
    {
        for (int ic = 0; ic < FLAT_SIZE; ic++)
        {
#pragma HLS PIPELINE
            fc_w_buf[oc][ic] = *fc_w++;
        }
        fc_bias_buf[oc] = *fc_bias++;
    }

    for (int oc = 0; oc < OUTPUT_CLASSES; oc++)
    {
        float acc = 0.f;
        for (int ic = 0; ic < FLAT_SIZE; ic++)
        {
#pragma HLS PIPELINE
            acc += flat_buf[ic] * fc_w_buf[oc][ic];
        }
        logits[oc] = acc + fc_bias_buf[oc];
    }

    for (int i = 0; i < OUTPUT_CLASSES; i++)
    {
#pragma HLS PIPELINE
        *output_data++ = logits[i];
    }
}


