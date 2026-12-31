#pragma once
#include <filesystem>
#include <fstream>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "gguf.h"

using std::string;
using std::to_string;
using std::runtime_error;

static uint ggType(const string &name) {
    if (name=="IQ4_NL") return IQ;
    if (name=="Q8_0") return Q8;
    if (name=="Q4_0") return Q4;
    if (name=="Q5_0") return Q5;
    if (name=="Q4_K") return Q4K;
    if (name=="Q5_K") return Q5K;
    if (name=="Q6_K") return Q6K;
    throw runtime_error("unsupported GGUF format "+name);
}
static size_t ggBytes(uint fmt, size_t n) {
    const uint bytes[] = {0,0,18,34,18,22,144,176,210};
    uint blockSize = fmt < Q4K ? 32 : 256;
    if (n%blockSize) throw runtime_error("invalid GGUF block");
    return n/blockSize*bytes[fmt];
}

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

    const Tensor &tensor(const string &key) const {
        auto it = files.find(key);
        if (it == files.end()) throw runtime_error("missing "+key);
        return it->second;
    }

    std::vector<uchar> raw(const string &key, size_t bytes, const string &type) {
        auto &t = tensor(key);
        if (t.type != type || t.bytes != int64_t(bytes)) throw runtime_error("invalid tensor "+key);
        std::ifstream f(std::filesystem::u8path(t.path), std::ios::binary);
        std::vector<uchar> data(bytes);
        if (!f.seekg(t.offset).read((char *)data.data(), bytes))
            throw runtime_error("cannot read " + key);
        return data;
    }

    // Expand quantized dense matrices and convert small F32 weights once.
    // The much larger experts stay packed in their native format.
    template<class T> T *read(const string &key, size_t count, const string &type) {
        auto &t = tensor(key);
        bool fp = type == "BF16" && t.type == "F32";
        bool quant = gguf && type == "BF16" && !fp && t.type != type;
        uint fmt = quant ? ggType(t.type) : 0;
        size_t bytes = quant ? ggBytes(fmt,count) : fp ? count*4 : count*sizeof(T);
        auto data = raw(key,bytes,quant || fp ? t.type : type);
        if (!fp && !quant) return (T *)gpu.allocate(bytes, data.data());

        std::vector<bf> converted(count);
        bool relative = key.find("attn_rel_bias") != string::npos;
        bool dynamic = (key == block+"attn_k_conv.weight" || key == block+"attn_v_conv.weight") &&
                       files.count(block+"attn_k_conv_proj.weight");
        for (size_t i = 0; i < count; i++) {
            float v;
            if (quant) v = ggValue(data.data(),fmt,i);
            else memcpy(&v,data.data()+i*4,4);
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
        auto key = gguf && !gg.empty() ? block+gg+".weight" : prefix+st;
        if (auto it = files.find(key); it != files.end() && it->second.type == "U32")
            return affine(key, n);
        return read<bf>(key, n, "BF16");
    }
    float *query(string st, string gg, size_t n) {
        return read<float>(gguf ? block+gg : st, n, "F32");
    }

    // llama.cpp stores gate rows before up rows, and separates the two
    // nibbles of a byte by 8 columns. Restore the publisher's order once.
    void nvfp4(Expert &e, const string &name, size_t n, uint width) {
        auto blocks = raw(name+".weight",n/64*36,"NVFP4");
        std::vector<uchar> codes(n/2), scales(n/16);
        for (uint row=0; row<n/width; ++row) {
            uint src = width==D ? row/D*D+(row%2)*(D/2)+(row%D)/2 : row;
            for (uint j=0; j<width/64; ++j) {
                auto b = blocks.data()+(src*(width/64)+j)*36;
                uint off = (row*(width/64)+j)*4;
                for (uint k=0; k<4; ++k) {
                    uchar scale = b[k]&127;
                    scales[off+k] = scale==127 ? 0 : scale;
                    auto q = b+4+k*8;
                    auto out = codes.data()+(off+k)*8;
                    for (uint x=0; x<4; ++x) {
                        out[x] = (q[2*x]&15)|(q[2*x+1]<<4);
                        out[x+4] = (q[2*x]>>4)|(q[2*x+1]&240);
                    }
                }
            }
        }
        e.data = (uchar *)gpu.allocate(codes.size(),codes.data());
        e.scales = (uchar *)gpu.allocate(scales.size(),scales.data());
        e.amax = read<float>(name+".scale",128,"F32");
        float one = 1.f;
        e.denom = (float *)gpu.allocate(sizeof(float),&one);
    }

    Expert expert(string bank, string gg, uint width) {
        const size_t n = size_t(128)*D*width;
        string key = prefix+"mlp.experts."+bank+"_weight";
        Expert e{};
        if (gguf) {
            string name = block+gg;
            auto &type = tensor(name+".weight").type;
            if (type == "NVFP4") nvfp4(e,name,n,width);
            else {
                e.format = ggType(type);
                e.data = read<uchar>(name+".weight",ggBytes(e.format,n),type);
            }
        } else {
            auto &type = tensor(key).type;
            // Ollama groups the unmodified bytes into U32 words. A raw
            // checkpoint names the same two banks U8/E4M3 and E4M3/U8.
            bool mx = type=="U32" ? size_t(tensor(key).bytes)==n : type=="F8_E4M3";
            if (type!="U32" && type!=(mx ? "F8_E4M3" : "U8"))
                throw runtime_error("unsupported expert "+key);
            e.format = mx ? MX : NV;
            e.data = read<uchar>(key, mx ? n : n/2, type);
            e.scales = read<uchar>(key+"_scale", n/(mx ? 32 : 16), type=="U8" ? "F8_E4M3" : "U8");
            if (!mx) {
                e.amax = read<float>(key+"_amax", 128, "F32");
                e.denom = read<float>(key+"_outer_scale_denominator", 1, "F32");
            }
        }
        if (e.format<=MX) gpu.reorder(e,width,e.format);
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
        bool spark = files.count("draft.fuse_weight");
        if (!spark && !files.count("draft.fc.weight")) return nullptr;
        auto linear = [&](string name, size_t n) { return weight(name+".weight","",n); };
        Draft &d = drafter;
        prefix = "draft.";
        d.norm = linear("norm",D);
        d.count = spark ? 3 : 5;
        d.heads = spark ? 24 : 32;
        d.intermediate = spark ? 4*D : 3*D;
        if (spark) {
            d.fuse = weight("fuse_weight","",16);
            d.mask = weight("mask_embed","",D);
            prefix += "markov_head.";
            d.mixNorm[3] = linear("dflare_norm",D);
            d.pred = linear("markov_w1",201024*256);
            d.recurrent = linear("rnn_proj",768*(512+2*D));
            d.recurrentBias = weight("rnn_proj.bias","",768);
            // Transpose once so both the projection and its bias fold
            // into the shared vocabulary head with a single multiplication.
            auto w = raw(prefix+"hidden_out.weight",D*256*2,"BF16");
            auto b = raw(prefix+"hidden_out.bias",D*2,"BF16");
            std::vector<bf> shift(FoldWidth*D);
            for (uint i=0; i<D*256; ++i) shift[i%256*D+i/256] = ((bf *)w.data())[i];
            memcpy(shift.data()+256*D,b.data(),D*2);
            d.shift = (bf *)gpu.allocate(shift.size()*2,shift.data());
        } else {
            d.fc = linear("fc",4*D*D);
            d.hidden = linear("hidden_norm",D);
            d.selector = linear("candidate_selector.hidden_projection",256*D);
            d.pred = weight("candidate_selector.predecessor_codebook","",201024*256);
            d.succ = weight("candidate_selector.successor_codebook","",201024*256);
        }
        for (uint i=0; i<d.count; i++) {
            auto &l = d.layers[i];
            prefix = "draft.layers."+to_string(i)+".";
            l.norm[0] = linear("input_layernorm",D);
            l.norm[1] = linear("post_attention_layernorm",D);
            if (spark) {
                d.mixNorm[i] = linear("dflare_norm",D);
                l.ctxK = linear("self_attn.k_proj_ctx",1024*D);
                l.ctxV = linear("self_attn.v_proj_ctx",1024*D);
                l.ctxNorm = linear("self_attn.k_norm_ctx",128);
            } else {
                for (int j=0; j<2; ++j) {
                    string c = j ? "mlp_conv." : "attention_conv.";
                    l.base[j] = weight(c+"base_kernel","",4*D);
                    l.taps[j] = linear(c+"kernel_projection",576*D);
                }
            }
            l.q = linear("self_attn.q_proj",d.heads*128*D);
            l.k = linear("self_attn.k_proj",1024*D);
            l.v = linear("self_attn.v_proj",1024*D);
            l.qn = linear("self_attn.q_norm",128);
            l.kn = linear("self_attn.k_norm",128);
            l.o = linear("self_attn.o_proj",d.heads*128*D);
            l.up = linear("mlp.up_proj",d.intermediate*D);
            l.gate = linear("mlp.gate_proj",d.intermediate*D);
            l.down = linear("mlp.down_proj",d.intermediate*D);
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
#ifndef __APPLE__
            gpu.fuse(l,sizes);
#endif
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
            l.up = expert("w13", "ffn_gate_up_exps", D);
            l.down = expert("w2", "ffn_down_exps", D/2);
            if (l.up.format != l.down.format && std::min(l.up.format,l.down.format)<=MX)
                throw runtime_error("incompatible expert pair in "+block);
        }
        return (Layer *)gpu.allocate(sizeof(layers), layers);
    }
};
