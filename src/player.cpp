#include "player.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

namespace {

// 1080p で 1 本あたり約 18MB。9 本同時再生でもメモリを圧迫しない程度に抑える
constexpr size_t kMaxVideoFrames = 6;
constexpr double kMaxAudioSec = 1.0;
constexpr int kMaxDecodeErrorLogs = 10;
// 映像が壊れていて絵が出ない場合でも、音声はこの時間が過ぎたら鳴らし始める
constexpr auto kMaxWaitForVideo = std::chrono::seconds(1);

std::string avErr(int e) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(e, buf, sizeof(buf));
    return buf;
}

// YUVJ 系をそのまま swscale に渡すと非推奨の警告が毎回出るので、
// 同じ並びの通常フォーマットに読み替え、レンジは sws_setColorspaceDetails で指定する
AVPixelFormat unJpegFormat(AVPixelFormat f) {
    switch (f) {
        case AV_PIX_FMT_YUVJ420P: return AV_PIX_FMT_YUV420P;
        case AV_PIX_FMT_YUVJ422P: return AV_PIX_FMT_YUV422P;
        case AV_PIX_FMT_YUVJ444P: return AV_PIX_FMT_YUV444P;
        case AV_PIX_FMT_YUVJ440P: return AV_PIX_FMT_YUV440P;
        case AV_PIX_FMT_YUVJ411P: return AV_PIX_FMT_YUV411P;
        default: return f;
    }
}

// 試す順に並べたハードウェアデコードの種類。vdpau は非推奨、vulkan は転送が遅いので使わない
constexpr AVHWDeviceType kHwTypes[] = {
    AV_HWDEVICE_TYPE_CUDA,  AV_HWDEVICE_TYPE_VAAPI,        AV_HWDEVICE_TYPE_D3D11VA,
    AV_HWDEVICE_TYPE_DXVA2, AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
};

bool hwDecodeDisabled() {
    const char* v = std::getenv("MULTI_PLAYER_HWDEC");
    return v && std::strcmp(v, "0") == 0;
}

// GPU デバイスの初期化は重くビデオメモリも使うので、全プレイヤーで 1 つを共有する。
// 失敗した種類も nullptr として覚え、開くたびに初期化を試さない。
// 再生中はずっと使うため、プロセス終了まで解放しない
AVBufferRef* sharedHwDevice(AVHWDeviceType type) {
    static std::mutex m;
    static std::map<AVHWDeviceType, AVBufferRef*> devices;
    std::lock_guard<std::mutex> lk(m);
    auto it = devices.find(type);
    if (it != devices.end()) return it->second;
    AVBufferRef* dev = nullptr;
    // 候補を順に試すので、ここでの失敗は表示しない（Intel/AMD 機で毎回 cuda の失敗が出て紛らわしいため）
    int r = av_hwdevice_ctx_create(&dev, type, nullptr, nullptr, 0);
    if (r < 0) {
        dev = nullptr;
    } else {
        std::fprintf(stderr, "ハードウェアデコード（%s）を使います\n",
                     av_hwdevice_get_type_name(type));
    }
    devices[type] = dev;
    return dev;
}

}  // namespace

std::unique_ptr<Player> Player::open(const std::string& path, std::string& err,
                                     bool enableAudio) {
    std::unique_ptr<Player> p(new Player());
    if (!p->init(path, err, enableAudio)) return nullptr;
    p->waitVideoUntil_ = std::chrono::steady_clock::now() + kMaxWaitForVideo;
    p->thread_ = std::thread(&Player::run, p.get());
    return p;
}

Player::~Player() {
    {
        std::lock_guard<std::mutex> lk(m_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    clearQueuesLocked();
    sws_freeContext(sws_);
    swr_free(&swr_);
    avcodec_free_context(&vctx_);
    avcodec_free_context(&actx_);
    avformat_close_input(&fmt_);
}

bool Player::openCodec(int index, AVCodecContext** out, std::string& err, bool allowHw) {
    AVStream* st = fmt_->streams[index];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) {
        err = std::string("対応していないコーデックです: ") + avcodec_get_name(st->codecpar->codec_id);
        return false;
    }
    AVCodecContext* ctx = avcodec_alloc_context3(codec);
    if (!ctx) {
        err = "デコーダの確保に失敗しました";
        return false;
    }
    int r = avcodec_parameters_to_context(ctx, st->codecpar);
    if (r >= 0) {
        ctx->thread_count = 0;
        ctx->pkt_timebase = st->time_base;
        if (allowHw && codec->type == AVMEDIA_TYPE_VIDEO) setupHwDecode(ctx, codec);
        r = avcodec_open2(ctx, codec, nullptr);
    }
    if (r < 0) {
        err = "デコーダを開けません: " + avErr(r);
        avcodec_free_context(&ctx);
        return false;
    }
    *out = ctx;
    return true;
}

void Player::setupHwDecode(AVCodecContext* ctx, const AVCodec* codec) {
    if (hwDecodeDisabled()) return;
    bool codecSupportsHw = false;
    for (AVHWDeviceType type : kHwTypes) {
        for (int i = 0;; ++i) {
            const AVCodecHWConfig* cfg = avcodec_get_hw_config(codec, i);
            if (!cfg) break;
            if (cfg->device_type != type || !(cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) {
                continue;
            }
            codecSupportsHw = true;
            AVBufferRef* dev = sharedHwDevice(type);
            if (!dev) break;
            ctx->hw_device_ctx = av_buffer_ref(dev);
            if (!ctx->hw_device_ctx) return;
            hwPixFmt_ = cfg->pix_fmt;
            ctx->opaque = this;
            ctx->get_format = &Player::selectFormat;
            // GPU デコードではフレームスレッドは速さに寄与せず、スレッドごとに
            // GPU 上の作業用画像が増えてビデオメモリを食うだけなので 1 本にする
            ctx->thread_count = 1;
            return;
        }
    }
    if (!codecSupportsHw) {
        std::fprintf(stderr, "この動画の形式（%s）は GPU デコードに対応していないため、CPU でデコードします\n",
                     codec->name);
        return;
    }
    static std::once_flag noDeviceLogged;
    std::call_once(noDeviceLogged, [] {
        std::fprintf(stderr, "GPU デコードを使えないため、CPU でデコードします\n");
    });
}

AVPixelFormat Player::selectFormat(AVCodecContext* ctx, const AVPixelFormat* fmts) {
    auto* self = static_cast<Player*>(ctx->opaque);
    for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == self->hwPixFmt_) return *p;
    }
    // GPU が対応しないプロファイル（4:4:4 など）は CPU デコードに切り替える。
    // FFmpeg は GPU 側の初期化に失敗した場合も、その形式を除いてここを呼び直すので、表示は 1 回に限る
    if (!self->swFallback_) {
        std::fprintf(stderr, "この動画は GPU でデコードできないため、CPU でデコードします\n");
        self->swFallback_ = true;
    }
    for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p) {
        const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(*p);
        if (d && !(d->flags & AV_PIX_FMT_FLAG_HWACCEL)) return *p;
    }
    return AV_PIX_FMT_NONE;
}

bool Player::reopenVideoForCpu() {
    AVCodecContext* ctx = nullptr;
    std::string err;
    if (!openCodec(vidx_, &ctx, err, false)) {
        std::fprintf(stderr, "CPU 用にデコーダを開き直せません（1 スレッドで続けます）: %s\n",
                     err.c_str());
        return false;
    }
    avcodec_free_context(&vctx_);
    vctx_ = ctx;
    return true;
}

bool Player::init(const std::string& path, std::string& err, bool enableAudio) {
    int r = avformat_open_input(&fmt_, path.c_str(), nullptr, nullptr);
    if (r < 0) {
        err = "ファイルを開けません: " + avErr(r);
        return false;
    }
    r = avformat_find_stream_info(fmt_, nullptr);
    if (r < 0) {
        err = "ストリーム情報を取得できません: " + avErr(r);
        return false;
    }

    std::string vErr, aErr;
    int v = av_find_best_stream(fmt_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    // 音楽ファイルのジャケット画像は動画として扱わない
    if (v >= 0 && !(fmt_->streams[v]->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
        if (openCodec(v, &vctx_, vErr)) vidx_ = v;
    }
    // 音声出力がないと音声キューが消費されずデコードが止まるため、音声ストリーム自体を開かない
    int a = av_find_best_stream(fmt_, AVMEDIA_TYPE_AUDIO, -1, vidx_, nullptr, 0);
    if (a >= 0 && !enableAudio) {
        aErr = "音声デバイスを開けないため、音声は再生できません";
        a = -1;
    }
    if (a >= 0 && openCodec(a, &actx_, aErr)) {
        AVChannelLayout outLayout = AV_CHANNEL_LAYOUT_STEREO;
        AVChannelLayout inLayout;
        if (actx_->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC) {
            av_channel_layout_default(&inLayout, actx_->ch_layout.nb_channels);
        } else {
            av_channel_layout_copy(&inLayout, &actx_->ch_layout);
        }
        r = swr_alloc_set_opts2(&swr_, &outLayout, AV_SAMPLE_FMT_FLT, kAudioRate, &inLayout,
                                actx_->sample_fmt, actx_->sample_rate, 0, nullptr);
        av_channel_layout_uninit(&inLayout);
        if (r >= 0) r = swr_init(swr_);
        if (r >= 0) {
            aidx_ = a;
        } else {
            aErr = "音声変換の初期化に失敗しました: " + avErr(r);
            swr_free(&swr_);
            avcodec_free_context(&actx_);
        }
    }

    if (vidx_ < 0 && aidx_ < 0) {
        err = "再生できる映像・音声がありません";
        if (!vErr.empty()) err += "\n" + vErr;
        if (!aErr.empty()) err += "\n" + aErr;
        return false;
    }
    if (!vErr.empty()) std::fprintf(stderr, "[%s] 映像: %s\n", path.c_str(), vErr.c_str());
    if (!aErr.empty()) std::fprintf(stderr, "[%s] 音声: %s\n", path.c_str(), aErr.c_str());

    if (fmt_->start_time != AV_NOPTS_VALUE) startTime_ = fmt_->start_time / double(AV_TIME_BASE);
    if (fmt_->duration != AV_NOPTS_VALUE) duration_ = fmt_->duration / double(AV_TIME_BASE);

    if (vidx_ >= 0 && vctx_->width > 0 && vctx_->height > 0) {
        AVRational sar = av_guess_sample_aspect_ratio(fmt_, fmt_->streams[vidx_], nullptr);
        double s = (sar.num > 0 && sar.den > 0) ? av_q2d(sar) : 1.0;
        aspect_ = vctx_->width * s / vctx_->height;
    }
    return true;
}

bool Player::queuesFullLocked() const {
    if (vidx_ >= 0 && vq_.size() >= kMaxVideoFrames) return true;
    if (aidx_ >= 0 && aqFrames_ >= int64_t(kMaxAudioSec * kAudioRate)) return true;
    return false;
}

void Player::clearQueuesLocked() {
    for (auto& f : vq_) av_frame_free(&f.frame);
    vq_.clear();
    aq_.clear();
    aqFrames_ = 0;
}

void Player::run() {
    AVPacket* pkt = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    int serial = 0;
    double skipUntil = -1e18;
    double lastTarget = 0.0;
    bool eof = false;

    while (true) {
        bool doSeek = false;
        double target = 0.0;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return quit_ || seekReq_ || (!eof && !queuesFullLocked()); });
            if (quit_) break;
            if (seekReq_) {
                doSeek = true;
                target = seekTarget_;
                serial = serial_;
                lastTarget = target;
                seekReq_ = false;
                eof_ = false;
                clearQueuesLocked();
            }
        }

        if (doSeek) {
            int64_t ts = int64_t((target + startTime_) * AV_TIME_BASE);
            int r = av_seek_frame(fmt_, -1, ts, AVSEEK_FLAG_BACKWARD);
            if (r < 0) std::fprintf(stderr, "シークに失敗しました: %s\n", avErr(r).c_str());
            if (vctx_) avcodec_flush_buffers(vctx_);
            if (actx_) avcodec_flush_buffers(actx_);
            if (swr_) {
                // 変換器内部に残ったシーク前のサンプルを捨てる
                swr_close(swr_);
                int sr = swr_init(swr_);
                if (sr < 0) {
                    std::fprintf(stderr, "音声変換の再初期化に失敗しました（以降は無音）: %s\n",
                                 avErr(sr).c_str());
                }
            }
            skipUntil = target;
            nextAudioPts_ = target;
            lastVideoPts_ = target;
            framesSinceSeek_ = 0;
            eof = false;
            continue;
        }

        int r = av_read_frame(fmt_, pkt);
        if (r == AVERROR(EAGAIN)) continue;
        if (r < 0) {
            if (r != AVERROR_EOF) std::fprintf(stderr, "読み込みエラー: %s\n", avErr(r).c_str());
            // デコーダ内部に溜まっている最後のフレームを吐き出させる
            if (vctx_) decodePacket(vctx_, nullptr, frame, serial, skipUntil);
            if (actx_) decodePacket(actx_, nullptr, frame, serial, skipUntil);
            eof = true;
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
            continue;
        }
        if (pkt->stream_index == vidx_) {
            decodePacket(vctx_, pkt, frame, serial, skipUntil);
        } else if (pkt->stream_index == aidx_) {
            decodePacket(actx_, pkt, frame, serial, skipUntil);
        }
        av_packet_unref(pkt);

        // GPU 用に開いたデコーダは 1 スレッドなので、CPU に切り替わったらスレッド数を自動にして
        // 開き直し、再生開始（またはシーク）位置からやり直す。切り替えは最初の映像より前に
        // 起き、音声も最初の映像が出るまで鳴らさないので、やり直しても再生は乱れない。
        // 映像を出した後に切り替わった場合は、参照フレームが失われて乱れるので開き直さない
        if (swFallback_ && !swReopened_) {
            swReopened_ = true;
            if (framesSinceSeek_ == 0 && reopenVideoForCpu()) {
                std::lock_guard<std::mutex> lk(m_);
                if (!seekReq_) {
                    seekReq_ = true;
                    seekTarget_ = lastTarget;
                }
            }
        }
    }

    av_frame_free(&frame);
    av_packet_free(&pkt);
}

void Player::decodePacket(AVCodecContext* ctx, const AVPacket* pkt, AVFrame* frame, int serial,
                          double skipUntil) {
    int r = avcodec_send_packet(ctx, pkt);
    // 壊れたパケット 1 つで再生全体を止めないよう、そのパケットだけ飛ばして続行する。
    // 壊れたファイルではパケットごとに失敗し得るので、ログは先頭の数件に限る
    if (r < 0 && r != AVERROR_EOF && r != AVERROR(EAGAIN)) {
        if (decodeErrors_ < kMaxDecodeErrorLogs) {
            std::fprintf(stderr, "%sのデコードに失敗したパケットを飛ばします: %s\n",
                         ctx == vctx_ ? "映像" : "音声", avErr(r).c_str());
            if (++decodeErrors_ == kMaxDecodeErrorLogs) {
                std::fprintf(stderr, "以降のデコードエラーは表示しません\n");
            }
        }
        return;
    }
    while (avcodec_receive_frame(ctx, frame) >= 0) {
        if (ctx == vctx_) {
            pushVideo(frame, serial, skipUntil);
        } else {
            pushAudio(frame, serial, skipUntil);
        }
        av_frame_unref(frame);
    }
}

void Player::pushVideo(AVFrame* frame, int serial, double skipUntil) {
    AVStream* st = fmt_->streams[vidx_];
    int64_t ts = frame->best_effort_timestamp;
    if (ts == AV_NOPTS_VALUE) ts = frame->pts;
    double pts;
    if (ts != AV_NOPTS_VALUE) {
        pts = ts * av_q2d(st->time_base) - startTime_;
    } else {
        AVRational fr = av_guess_frame_rate(fmt_, st, nullptr);
        pts = lastVideoPts_ + (fr.num > 0 ? av_q2d(av_inv_q(fr)) : 1.0 / 30.0);
    }
    lastVideoPts_ = pts;
    if (pts < skipUntil - 0.001) return;

    // GPU 上の画像はメインメモリに転送してから扱う（8bit なら NV12 で届く）
    AVFrame* swFrame = nullptr;
    if (frame->hw_frames_ctx) {
        swFrame = av_frame_alloc();
        if (!swFrame) return;
        int r = av_hwframe_transfer_data(swFrame, frame, 0);
        if (r >= 0) r = av_frame_copy_props(swFrame, frame);
        if (r < 0) {
            if (decodeErrors_ < kMaxDecodeErrorLogs) {
                ++decodeErrors_;
                std::fprintf(stderr, "GPU からの映像の転送に失敗しました: %s\n", avErr(r).c_str());
            }
            av_frame_free(&swFrame);
            return;
        }
        frame = swFrame;
    }

    // SDL の YUV テクスチャはリミテッドレンジ前提なので、フルレンジは変換して合わせる
    AVPixelFormat srcFmt = unJpegFormat(AVPixelFormat(frame->format));
    bool fullRange = srcFmt != frame->format || frame->color_range == AVCOL_RANGE_JPEG;
    bool direct = frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_NV12;
    AVFrame* out = nullptr;
    if (direct && !fullRange) {
        out = swFrame ? swFrame : av_frame_clone(frame);
        swFrame = nullptr;
    } else {
        out = av_frame_alloc();
        if (out) {
            out->format = AV_PIX_FMT_YUV420P;
            out->width = frame->width;
            out->height = frame->height;
            if (av_frame_get_buffer(out, 0) < 0 ||
                !ensureSws(frame->width, frame->height, srcFmt, fullRange)) {
                av_frame_free(&out);
            } else {
                sws_scale(sws_, frame->data, frame->linesize, 0, frame->height, out->data,
                          out->linesize);
            }
        }
        av_frame_free(&swFrame);
    }
    if (!out) return;

    ++framesSinceSeek_;
    std::lock_guard<std::mutex> lk(m_);
    vq_.push_back({out, pts, serial});
}

bool Player::ensureSws(int w, int h, AVPixelFormat srcFmt, bool fullRange) {
    // 初期化に失敗した条件でも記録しておき、同じ条件では再試行もログも繰り返さない
    if (swsW_ == w && swsH_ == h && swsFmt_ == srcFmt && swsFullRange_ == fullRange) {
        return sws_ != nullptr;
    }
    swsW_ = w;
    swsH_ = h;
    swsFmt_ = srcFmt;
    swsFullRange_ = fullRange;
    sws_freeContext(sws_);
    // 入出力が同じ形式・サイズだと swscale は単純コピーの経路を選び、後から
    // sws_setColorspaceDetails でレンジを変えても反映されない。初期化前にレンジを渡す
    sws_ = sws_alloc_context();
    if (!sws_) return false;
    av_opt_set_int(sws_, "srcw", w, 0);
    av_opt_set_int(sws_, "srch", h, 0);
    av_opt_set_int(sws_, "src_format", srcFmt, 0);
    av_opt_set_int(sws_, "dstw", w, 0);
    av_opt_set_int(sws_, "dsth", h, 0);
    av_opt_set_int(sws_, "dst_format", AV_PIX_FMT_YUV420P, 0);
    av_opt_set_int(sws_, "src_range", fullRange ? 1 : 0, 0);
    av_opt_set_int(sws_, "dst_range", 0, 0);
    av_opt_set_int(sws_, "sws_flags", SWS_BILINEAR, 0);
    int r = sws_init_context(sws_, nullptr, nullptr);
    if (r < 0) {
        std::fprintf(stderr, "映像の色変換を初期化できません: %s\n", avErr(r).c_str());
        sws_freeContext(sws_);
        sws_ = nullptr;
        return false;
    }
    return true;
}

void Player::pushAudio(AVFrame* frame, int serial, double skipUntil) {
    AVStream* st = fmt_->streams[aidx_];
    int64_t ts = frame->best_effort_timestamp;
    double pts = ts != AV_NOPTS_VALUE ? ts * av_q2d(st->time_base) - startTime_ : nextAudioPts_;

    int cap = swr_get_out_samples(swr_, frame->nb_samples);
    if (cap <= 0) return;
    std::vector<float> buf(size_t(cap) * kAudioChannels);
    uint8_t* outp = reinterpret_cast<uint8_t*>(buf.data());
    int n = swr_convert(swr_, &outp, cap, const_cast<const uint8_t**>(frame->extended_data),
                        frame->nb_samples);
    if (n <= 0) return;
    buf.resize(size_t(n) * kAudioChannels);

    double dur = n / double(kAudioRate);
    nextAudioPts_ = pts + dur;
    if (pts + dur < skipUntil) return;

    std::lock_guard<std::mutex> lk(m_);
    aq_.push_back({std::move(buf), 0, pts, serial});
    aqFrames_ += n;
}

void Player::setPausedInternal(bool p) {
    paused_ = p;
    clock_.setPaused(p);
}

void Player::togglePause() {
    if (ended_) {
        seek(0.0);
        setPausedInternal(false);
        return;
    }
    setPausedInternal(!paused_);
}

void Player::seek(double sec) {
    if (duration_ > 0) sec = std::clamp(sec, 0.0, duration_);
    if (sec < 0) sec = 0;
    {
        std::lock_guard<std::mutex> lk(m_);
        seekReq_ = true;
        seekTarget_ = sec;
        ++serial_;
        forceShow_ = true;
        waitVideoUntil_ = std::chrono::steady_clock::now() + kMaxWaitForVideo;
        eof_ = false;
        ended_ = false;
    }
    clock_.set(sec);
    cv_.notify_all();
}

double Player::position() const {
    if (ended_) return duration_;
    double p = std::max(0.0, clock_.get());
    if (duration_ > 0) p = std::min(p, duration_);
    return p;
}

void Player::setVolume(float v) { volume_ = std::clamp(v, 0.0f, 1.0f); }

AVFrame* Player::fetchVideoFrame() {
    AVFrame* result = nullptr;
    {
        std::lock_guard<std::mutex> lk(m_);
        while (!vq_.empty() && vq_.front().serial != serial_) {
            av_frame_free(&vq_.front().frame);
            vq_.pop_front();
        }
        if (forceShow_) {
            // シーク直後は一時停止中でも移動先の絵を出したいので、時計を待たずに表示する
            if (!vq_.empty()) {
                // 映像のみのファイルでは、開いてから最初の絵が出るまでの時間で時計が先に進み、
                // 冒頭のフレームが捨てられてしまう。表示した絵の位置に時計を合わせ直す。
                // 音声があれば音声出力側が時計を合わせるので、ここでは触らない
                if (aidx_ < 0) clock_.set(vq_.front().pts);
                result = vq_.front().frame;
                vq_.pop_front();
                forceShow_ = false;
            }
        } else {
            double now = clock_.get();
            while (!vq_.empty() && vq_.front().pts <= now) {
                av_frame_free(&result);
                result = vq_.front().frame;
                vq_.pop_front();
            }
        }
    }
    if (result) cv_.notify_all();
    return result;
}

void Player::update() {
    if (paused_ || ended_) return;
    bool done;
    {
        std::lock_guard<std::mutex> lk(m_);
        done = eof_ && !seekReq_ && vq_.empty() && aq_.empty();
    }
    if (done) {
        ended_ = true;
        setPausedInternal(true);
    }
}

void Player::mixAudio(float* out, int frames) {
    if (paused_ || aidx_ < 0) return;
    float vol = volume_;
    bool consumed = false;
    {
        std::lock_guard<std::mutex> lk(m_);
        // GPU デコードは最初の 1 枚が出るまでに時間がかかる。その間に音声を進めると
        // 時計が先行し、冒頭の映像が遅れ扱いで捨てられるので、最初の絵が出るまで待つ
        // 映像が先に終わる動画で映像のない区間にいる場合は、音声だけがすぐ満杯まで溜まるので、
        // そこで待つのをやめる（通常の動画では最初の映像より先に満杯になることはない）
        if (vidx_ >= 0 && forceShow_ && !eof_ &&
            aqFrames_ < int64_t(kMaxAudioSec * kAudioRate) &&
            std::chrono::steady_clock::now() < waitVideoUntil_) {
            return;
        }
        bool clockSet = false;
        int need = frames;
        float* dst = out;
        while (need > 0 && !aq_.empty()) {
            AudioChunk& c = aq_.front();
            size_t avail = (c.samples.size() - c.offset) / kAudioChannels;
            if (c.serial != serial_) {
                aqFrames_ -= int64_t(avail);
                aq_.pop_front();
                continue;
            }
            if (!clockSet) {
                clock_.set(c.pts + double(c.offset / kAudioChannels) / kAudioRate);
                clockSet = true;
            }
            size_t n = std::min<size_t>(size_t(need), avail);
            const float* src = c.samples.data() + c.offset;
            for (size_t i = 0; i < n * kAudioChannels; ++i) dst[i] += src[i] * vol;
            dst += n * kAudioChannels;
            need -= int(n);
            c.offset += n * kAudioChannels;
            aqFrames_ -= int64_t(n);
            consumed = true;
            if (c.offset >= c.samples.size()) aq_.pop_front();
        }
    }
    if (consumed) cv_.notify_all();
}
