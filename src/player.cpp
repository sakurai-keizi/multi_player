#include "player.h"

#include <algorithm>
#include <cstdio>

namespace {

// 1080p で 1 本あたり約 18MB。9 本同時再生でもメモリを圧迫しない程度に抑える
constexpr size_t kMaxVideoFrames = 6;
constexpr double kMaxAudioSec = 1.0;

std::string avErr(int e) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(e, buf, sizeof(buf));
    return buf;
}

}  // namespace

std::unique_ptr<Player> Player::open(const std::string& path, std::string& err) {
    std::unique_ptr<Player> p(new Player());
    if (!p->init(path, err)) return nullptr;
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

bool Player::openCodec(int index, AVCodecContext** out, std::string& err) {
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

bool Player::init(const std::string& path, std::string& err) {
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
    int a = av_find_best_stream(fmt_, AVMEDIA_TYPE_AUDIO, -1, vidx_, nullptr, 0);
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
                swr_init(swr_);
            }
            skipUntil = target;
            nextAudioPts_ = target;
            lastVideoPts_ = target;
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
    }

    av_frame_free(&frame);
    av_packet_free(&pkt);
}

void Player::decodePacket(AVCodecContext* ctx, const AVPacket* pkt, AVFrame* frame, int serial,
                          double skipUntil) {
    int r = avcodec_send_packet(ctx, pkt);
    // 壊れたパケット 1 つで再生全体を止めないよう、そのパケットだけ飛ばして続行する
    if (r < 0 && r != AVERROR_EOF && r != AVERROR(EAGAIN)) return;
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

    AVFrame* out = nullptr;
    if (frame->format == AV_PIX_FMT_YUV420P || frame->format == AV_PIX_FMT_YUVJ420P) {
        out = av_frame_clone(frame);
    } else {
        out = av_frame_alloc();
        if (!out) return;
        out->format = AV_PIX_FMT_YUV420P;
        out->width = frame->width;
        out->height = frame->height;
        if (av_frame_get_buffer(out, 0) < 0) {
            av_frame_free(&out);
            return;
        }
        sws_ = sws_getCachedContext(sws_, frame->width, frame->height,
                                    AVPixelFormat(frame->format), frame->width, frame->height,
                                    AV_PIX_FMT_YUV420P, SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!sws_) {
            av_frame_free(&out);
            return;
        }
        sws_scale(sws_, frame->data, frame->linesize, 0, frame->height, out->data, out->linesize);
    }
    if (!out) return;

    std::lock_guard<std::mutex> lk(m_);
    vq_.push_back({out, pts, serial});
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
