#pragma once
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using std::string;
using std::to_string;
using std::runtime_error;

struct Tensor {
    string type, path;
    int64_t offset, bytes;
};

struct Weights {
    Device &gpu;
    bool gguf;
    std::unordered_map<string, Tensor> files;
    string prefix, block;
    Layer layers[25]{};
    Draft drafter{};

    std::vector<uchar> raw(const string &key, size_t bytes, string type) {
        auto it = files.find(key);
        if (it == files.end()) throw runtime_error("missing "+key);
        auto &t = it->second;
        if (t.type != type || t.bytes != int64_t(bytes)) throw runtime_error("invalid tensor "+key);
        std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(t.path.c_str(), "rb"), fclose);
        std::vector<uchar> data(bytes);
        if (!f || fseeko(f.get(), t.offset, SEEK_SET) || fread(data.data(), 1, bytes, f.get()) != bytes)
            throw runtime_error("cannot read " + key);
        return data;
    }

    // GGUF's dense matrices are Q8_0 and its small weights are F32. Convert
    // those once. The much larger experts stay packed in their native format.
    template<class T> T *read(const string &key, size_t count, const string &type) {
        auto it = files.find(key);
        if (it == files.end()) throw runtime_error("missing " + key);
        auto &t = it->second;
        bool q8 = type == "BF16" && t.type == "Q8_0";
        bool fp = type == "BF16" && t.type == "F32";
        size_t bytes = q8 ? count / 32 * 34 : fp ? count * 4 : count * sizeof(T);
        if ((!q8 && !fp && type != t.type) || t.bytes != int64_t(bytes))
            throw runtime_error("unexpected type or size for " + key + " (" + t.type + ")");
        auto data = raw(key,bytes,t.type);
        if (!fp && !q8) return (T *)gpu.allocate(bytes, data.data());

        std::vector<bf> converted(count);
        bool relative = key.find("attn_rel_bias") != string::npos;
        bool dynamic = (key == block+"attn_k_conv.weight" || key == block+"attn_v_conv.weight") &&
                       files.count(block+"attn_k_conv_proj.weight");
        for (size_t i = 0; i < count; i++) {
            auto b = data.data() + (q8 ? i/32*34 : i*4);
            float v;
            if (q8) {
                _Float16 scale;
                memcpy(&scale, b, sizeof(scale));
                v = float(scale) * int8_t(b[2+i%32]);
            } else {
                memcpy(&v, b, sizeof(v));
            }
            uint bits;
            memcpy(&bits, &v, 4);
            size_t j = i;
            if (relative) j = (i%16)*1024 + i/16;
            if (dynamic) j = (3-i%4)*1024 + i/4;
            converted[j] = (bits + 0x7fff + ((bits >> 16)&1)) >> 16;
        }
        return (T *)gpu.allocate(count*2, converted.data());
    }

    bf *weight(string st, string gg, size_t n) {
        auto key = gguf ? block+gg+".weight" : prefix+st;
        if (auto it = files.find(key); it != files.end() && it->second.type == "U32")
            return affine(key, n);
        return read<bf>(key, n, "BF16");
    }
    float *query(string st, string gg, size_t n) {
        return read<float>(gguf ? block+gg : st, n, "F32");
    }

    Expert expert(string bank, string gg, uint width, uint format) {
        const size_t n = size_t(128)*D*width;
        string key = prefix+"mlp.experts."+bank+"_weight";
        Expert e{};
        if (gguf) {
            e.data = format == IQ ? read<uchar>(block+gg+".weight", n/32*18, "IQ4_NL")
                                  : read<uchar>(block+gg+".weight", n/32*34, "Q8_0");
        } else {
            e.data = read<uchar>(key, format == MX ? n : n/2, "U32");
            e.scales = read<uchar>(key+"_scale", n/(format == MX ? 32 : 16), "U8");
#ifndef __APPLE__
            gpu.reorder(e,width,format);
#endif
            if (format == NV) {
                e.amax = read<float>(key+"_amax", 128, "F32");
                e.denom = read<float>(key+"_outer_scale_denominator", 1, "F32");
            }
        }
        return e;
    }

    // DFlash2 projections use group-64 affine bytes. Expand them once and
    // share the target's BF16 matrix kernels for all its projections.
    bf *affine(const string &key, size_t n) {
        if (n%64) throw runtime_error("invalid affine group size");
        auto data = raw(key, n, "U32");
        auto scales = raw(key+".scale", n/32, "BF16");
        auto biases = raw(key+".bias", n/32, "BF16");
        auto value = [](const uchar *p) {
            float f = 0;
            memcpy((uchar *)&f+2, p, 2);
            return f;
        };
        std::vector<bf> w(n);
        for (size_t i=0; i<n; i+=64) {
            float scale = value(scales.data()+i/32), bias = value(biases.data()+i/32);
            for (int j=0; j<64; ++j) {
                float x = data[i+j]*scale+bias;
                uint bits;
                memcpy(&bits, &x, 4);
                w[i+j] = (bits+0x7fff+((bits>>16)&1))>>16;
            }
        }
        return (bf *)gpu.allocate(n*2,w.data());
    }

    Draft *draft() {
        if (!files.count("draft.fc.weight")) return nullptr;
        auto linear = [&](string name, size_t n) { return affine(prefix+name+".weight", n); };
        Draft &d = drafter;
        prefix = "draft.";
        d.fc = linear("fc",4*D*D);
        d.hidden = weight("hidden_norm.weight","",D);
        d.norm = weight("norm.weight","",D);
        d.selector = linear("candidate_selector.hidden_projection",256*D);
        d.pred = weight("candidate_selector.predecessor_codebook","",201024*256);
        d.succ = weight("candidate_selector.successor_codebook","",201024*256);
        for (int i=0; i<5; i++) {
            auto &l = d.layers[i];
            prefix = "draft.layers."+to_string(i)+".";
            for (int j=0; j<2; ++j) {
                string c = j ? "mlp_conv." : "attention_conv.";
                l.base[j] = weight(c+"base_kernel","",4*D);
                l.taps[j] = linear(c+"kernel_projection",576*D);
                l.norm[j] = weight(j ? "post_attention_layernorm.weight" : "input_layernorm.weight","",D);
            }
            l.q = linear("self_attn.q_proj",4096*D);
            l.k = linear("self_attn.k_proj",1024*D);
            l.v = linear("self_attn.v_proj",1024*D);
            l.qn = weight("self_attn.q_norm.weight","",128);
            l.kn = weight("self_attn.k_norm.weight","",128);
            l.o = linear("self_attn.o_proj",4096*D);
            l.up = linear("mlp.up_proj",6912*D);
            l.gate = linear("mlp.gate_proj",6912*D);
            l.down = linear("mlp.down_proj",6912*D);
        }
        return (Draft *)gpu.allocate(sizeof(d),&d);
    }

    Layer *bind(Step &s) {
        s.embed = weight("embed.weight", "token_embd", 201024*D);
        s.embedNorm = weight("embed_norm.weight", "token_embd_norm", D);
        s.head = weight("unembed.weight", "output", 201024*D);
        auto &final = layers[24].input[0];
        final.norm = weight("norm.weight", "output_norm", D);
        final.query = query("attn_res.output_query", "output_res_query.weight", D);
        const float *cross[2]{};
        if (!gguf) {
            cross[0] = query("middle_cycle_cross_pass_queries", "", 24*D);
            cross[1] = query("middle_cycle_cross_pass_kv_queries", "", 24*D);
        }
        for (int i = 0; i < 24; ++i) {
            auto &l = layers[i];
            prefix = "layers."+to_string(i)+".";
            block = "blk."+to_string(i)+".";
            bool global = i%6 == 5;
            l.globalAttn = global;
            bool core = i >= 6 && i < 18;
            auto a = i ? query("attn_res.attn_queries."+to_string(i-1), "attn_res_query.weight", global ? 3*D : D) : final.query;
            auto msg = core && gguf ? query("", "loop_msg_query.weight", 4*D) : nullptr;
            for (int j = 0; j < 4; ++j) {
                string kind[] = {"attn", "k", "v", "mlp"};
                string part[] = {"q", "k", "v", "ffn"};
                auto &x = l.input[j];
                if (j == 3) {
                    x.query = query("attn_res.mlp_queries."+to_string(i), "ffn_res_query.weight", D);
                    x.norm = weight("mlp_norm.weight", "ffn_norm", D);
                } else {
                    x.query = a + (global ? j*D : 0);
                    x.norm = global ? weight(part[j]+"_input_norm.weight", "attn_"+part[j]+"_inp_norm", D)
                                    : j ? l.input[0].norm : weight("attn_norm.weight", "attn_norm", D);
                }
                if (!core) continue;
                x.message = gguf ? msg + j*D : cross[j == 1 || j == 2] + (2*(i-6)+(j>=2))*D;
                string c = "controllers."+kind[j]+".", g = "loop_"+part[j]+"_ctrl_";
                x.down = weight(c+"down_weight", g+"down", 64*2*D);
                x.gain = weight(c+"gain_weight", g+"gain", D*64);
                x.forget = weight(c+"forget_weight", g+"forget", D*64);
            }
            string names[] = {"wq_du.weight","wr_du.weight","gate_attn.weight","attn_sink_proj.weight",
                              "wk_dv.weight","wv_dv.weight","k_sconv.weight_proj","v_sconv.weight_proj"};
            string gg[] = {"q","rel","gate","sink_proj","k","v","k_conv_proj","v_conv_proj"};
            int sizes[] = {3072,384,3072,24,1024,1024,32,32};
            for (int j = 0; j < (global ? 8 : 6); j++)
                l.proj[j] = weight("attn."+names[j], "attn_"+gg[j], sizes[j]*D);
            for (int j = 0; j < 2; j++) {
                string c = j ? "v" : "k";
                l.conv[j] = weight("attn."+c+"_sconv."+(global ? "static_w" : "weight"), "attn_"+c+"_conv", 4096);
            }
            l.conv[2] = weight("attn_sconv.weight", "attn_post_conv", 4*D);
            l.conv[3] = weight("mlp_sconv.weight", "ffn_post_conv", 4*D);
            l.qScale = weight("attn.q_l2_clip.scale", "attn_q_clip", 3072);
            l.rScale = weight("attn.rel_l2_clip.scale", "attn_rel_clip", 384);
            l.relative = weight("attn.rel_logits_proj.proj", "attn_rel_bias", 16*1024);
            l.out = weight("attn.wo_ud.weight", "attn_output", D*3072);
            l.router = weight("mlp.gate.weight", "ffn_gate_inp", D*128);
            l.bias = query(prefix+"mlp.gate.bias", "exp_probs_b.bias", 128);
            l.format = gguf ? (i < 20 ? IQ : Q8) : (i < 20 ? NV : MX);
            l.up = expert("w13", "ffn_gate_up_exps", D, l.format);
            l.down = expert("w2", "ffn_down_exps", D/2, l.format);
        }
        return (Layer *)gpu.allocate(sizeof(layers), layers);
    }
};
