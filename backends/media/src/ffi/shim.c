/*
 * The FFmpeg shim of the media crate, written for the FFmpeg 8.1 libraries
 * whose versions `build.rs` states.
 *
 * It includes the libav* headers and exposes a small C interface of the
 * crate's own: encode one media unit and one audio track, assemble an MP4 from
 * encoded units, decode an audio track to planar float, decode a reference
 * video's clip to RGB24, and inspect an encoded file. Rust declares only these
 * functions, so the crate follows FFmpeg's ABI without mirroring its structs.
 *
 * What the encoder guarantees:
 *
 * - Each encoder is the one its `UsvEncoder` names, opened from the encoder's
 *   own option defaults (`avcodec_alloc_context3` with the encoder applies
 *   them) with the stated private options, bit rate and thread count. The
 *   threads are slice threads: libx264 reads slice threading as its
 *   sliced-threads mode and codes every frame as one slice per thread.
 * - Video frames arrive as RGB24 and are converted to yuv420p by swscale's
 *   bilinear filter, with both frames' color space and range unspecified, in
 *   a scaler whose thread count is set before its first frame and which
 *   `sws_scale_frame` drives.
 * - Packets are rebased from the encoder's time base to the time base the MP4
 *   muxer gave the track when it wrote the header, and the encoders write
 *   global headers when the container asks for them.
 *
 * Every input is read through a custom I/O context over memory or a file
 * descriptor, through the demuxers its caller names and no other, and a
 * demuxer's request to open another file or URL is refused: media never makes
 * the process read anything but its own bytes, nor reach a demuxer it was not
 * written for.
 *
 * Every call that reads media runs against a deadline its caller states: the
 * input's reads, FFmpeg's interrupt callback and the call's own demux and
 * decode loops stop once it has passed, so a call on hostile media ends in
 * time with a failure rather than running on.
 *
 * A nonzero failure code leaves a message in a thread-local buffer that
 * `usv_error` returns; `USV_INVALID` marks a failure of the media rather than
 * of the codec (a unit without video, a track without audio).
 */

#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/bprint.h>
#include <libavutil/channel_layout.h>
#include <libavutil/dict.h>
#include <libavutil/display.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libavutil/time.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define USV_OK 0
#define USV_ERROR (-1)
/* A failure of the media itself rather than of the codec: a unit without a
 * video stream, a track without audio. Rust reports these as invalid-input
 * errors. */
#define USV_INVALID (-2)
/* A serving encoder the runtime does not provide; the message is its name. */
#define USV_MISSING_CODEC (-3)

/* The buffer of every custom I/O context: FFmpeg's own default I/O block. */
#define IO_BLOCK 32768

/* Stereo interleaved int16 PCM channels, matching `codec::PCM_CHANNELS`. */
#define USV_PCM_CHANNELS 2

/* Compile-time ABI contract locked against Rust's `src/ffi.rs` and `src/codec.rs`. */
_Static_assert(USV_OK == 0, "USV_OK must match ffi.rs");
_Static_assert(USV_ERROR == -1, "USV_ERROR must match ffi.rs");
_Static_assert(USV_INVALID == -2, "USV_INVALID must match ffi.rs");
_Static_assert(USV_MISSING_CODEC == -3, "USV_MISSING_CODEC must match ffi.rs");
_Static_assert(USV_PCM_CHANNELS == 2, "USV_PCM_CHANNELS must match codec::PCM_CHANNELS");

/* Minimal probe parameters used by `usv_require_codecs` to verify encoder availability. */
#define USV_PROBE_WIDTH 16
#define USV_PROBE_HEIGHT 16
#define USV_PROBE_FPS 25
#define USV_PROBE_AUDIO_RATE 48000

static int checked_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int checked_add_i64(int64_t a, int64_t b, int64_t *out) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) {
        return 0;
    }
    *out = a + b;
    return 1;
}

/* One encoder as the crate declares it (`codec::VIDEO_ENCODER` and
 * `codec::AUDIO_ENCODER` on the Rust side, which lays out the same struct). */
typedef struct {
    /* The encoder, as FFmpeg names it. */
    const char *name;
    /* Its private options: `key=value` pairs separated by `:`. */
    const char *options;
    /* Slice threads. */
    int threads;
    /* Bits per second; 0 leaves the rate to the encoder's own rate control. */
    int64_t bit_rate;
} UsvEncoder;

#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(UsvEncoder) == 32, "UsvEncoder size must match Rust RawEncoder");
_Static_assert(_Alignof(UsvEncoder) == 8, "UsvEncoder align must match Rust RawEncoder");
_Static_assert(offsetof(UsvEncoder, name) == 0, "UsvEncoder.name offset mismatch");
_Static_assert(offsetof(UsvEncoder, options) == 8, "UsvEncoder.options offset mismatch");
_Static_assert(offsetof(UsvEncoder, threads) == 16, "UsvEncoder.threads offset mismatch");
_Static_assert(offsetof(UsvEncoder, bit_rate) == 24, "UsvEncoder.bit_rate offset mismatch");
#endif

static _Thread_local char usv_error_message[512];

const char *usv_error(void) { return usv_error_message; }

static int fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(usv_error_message, sizeof(usv_error_message), format, args);
    va_end(args);
    return USV_ERROR;
}

static int fail_averror(const char *context, int code) {
    char reason[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(code, reason, sizeof(reason));
    return fail("%s: %s", context, reason);
}

/* A serving encoder the runtime does not provide; Rust reports its name in
 * Error::MissingCodec. */
static int fail_missing_codec(const char *name) {
    snprintf(usv_error_message, sizeof(usv_error_message), "%s", name);
    return USV_MISSING_CODEC;
}

/* A failure of the media itself, which Rust reports as an invalid input. */
static int fail_invalid(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(usv_error_message, sizeof(usv_error_message), format, args);
    va_end(args);
    return USV_INVALID;
}

/* ---- growable byte buffer ------------------------------------------------ */

typedef struct {
    uint8_t *data;
    /* Bytes the buffer holds: the high-water mark of the muxer's writes, or
     * the accumulated samples of a decode. */
    size_t size;
    size_t capacity;
    /* Where the next write lands. The MP4 muxer seeks back to rewrite box
     * sizes, so an output buffer is written at this position, not appended. */
    size_t position;
    /* Caller-configured upper bound in bytes (`ChildLimits::output_bytes`). */
    size_t max_bytes;
} Buffer;

static void buffer_free(Buffer *buffer) {
    av_freep(&buffer->data);
    buffer->size = 0;
    buffer->capacity = 0;
    buffer->position = 0;
}

static int buffer_reserve(Buffer *buffer, size_t extra) {
    size_t max_bytes = buffer->max_bytes;
    size_t wanted = 0;
    if (max_bytes == 0 || !checked_add_size(buffer->size, extra, &wanted) || wanted > max_bytes) {
        return fail("media buffer would exceed the %zu-byte output limit", max_bytes);
    }
    if (wanted <= buffer->capacity) {
        return USV_OK;
    }
    size_t capacity = buffer->capacity ? buffer->capacity : 65536;
    if (capacity > max_bytes) {
        capacity = max_bytes;
    }
    while (capacity < wanted) {
        if (capacity > max_bytes / 2) {
            capacity = max_bytes;
            break;
        }
        capacity *= 2;
    }
    uint8_t *grown = av_realloc(buffer->data, capacity);
    if (!grown) {
        return fail("out of memory growing a media buffer to %zu bytes", capacity);
    }
    buffer->data = grown;
    buffer->capacity = capacity;
    return USV_OK;
}

static int buffer_append(Buffer *buffer, const uint8_t *data, size_t size) {
    if (buffer_reserve(buffer, size) != USV_OK) {
        return USV_ERROR;
    }
    memcpy(buffer->data + buffer->size, data, size);
    buffer->size += size;
    return USV_OK;
}

void usv_free(void *pointer) { av_free(pointer); }

/* ---- AVIO over memory ---------------------------------------------------- */

/* Writes at the buffer's position, extending it and zero-filling a gap when
 * the muxer seeks past the end (as it does for the boxes it reserves). */
static int write_packet(void *opaque, const uint8_t *data, int size) {
    Buffer *buffer = opaque;
    if (size <= 0) {
        return 0;
    }
    size_t end = 0;
    if (buffer->max_bytes == 0 ||
        !checked_add_size(buffer->position, (size_t)size, &end) || end > buffer->max_bytes) {
        return AVERROR(ENOMEM);
    }
    if (end > buffer->size) {
        if (buffer_reserve(buffer, end - buffer->size) != USV_OK) {
            return AVERROR(ENOMEM);
        }
        if (buffer->position > buffer->size) {
            memset(buffer->data + buffer->size, 0, buffer->position - buffer->size);
        }
        buffer->size = end;
    }
    memcpy(buffer->data + buffer->position, data, (size_t)size);
    buffer->position = end;
    return size;
}

/* The seek the MP4 muxer needs: it writes the movie box after the media and
 * then rewrites the sizes it reserved at the front. */
static int64_t seek_output(void *opaque, int64_t offset, int whence) {
    Buffer *buffer = opaque;
    int64_t base;
    switch (whence & ~AVSEEK_FORCE) {
        case SEEK_SET:
            base = 0;
            break;
        case SEEK_CUR:
            base = (int64_t)buffer->position;
            break;
        case SEEK_END:
            base = (int64_t)buffer->size;
            break;
        case AVSEEK_SIZE:
            return (int64_t)buffer->size;
        default:
            return AVERROR(EINVAL);
    }
    int64_t wanted = 0;
    if (buffer->max_bytes == 0 || !checked_add_i64(base, offset, &wanted) || wanted < 0 ||
        (uint64_t)wanted > buffer->max_bytes) {
        return AVERROR(EINVAL);
    }
    buffer->position = (size_t)wanted;
    return wanted;
}

/* Opens an MP4 output context that writes into `buffer`, whose bytes the
 * caller owns after `finish_output`. */
static int open_output_memory(AVFormatContext **output, Buffer *buffer) {
    AVFormatContext *context = NULL;
    int code = avformat_alloc_output_context2(&context, NULL, "mp4", NULL);
    if (code < 0 || !context) {
        return fail_averror("allocating the MP4 muxer", code);
    }
    uint8_t *io_buffer = av_malloc(IO_BLOCK);
    if (!io_buffer) {
        avformat_free_context(context);
        return fail("out of memory allocating an MP4 I/O buffer");
    }
    AVIOContext *io = avio_alloc_context(io_buffer, IO_BLOCK, 1, buffer, NULL,
                                         write_packet, seek_output);
    if (!io) {
        av_free(io_buffer);
        avformat_free_context(context);
        return fail("out of memory allocating the MP4 I/O context");
    }
    context->pb = io;
    context->flags |= AVFMT_FLAG_CUSTOM_IO;
    *output = context;
    return USV_OK;
}

/* Flushes and releases an output context opened by `open_output_memory`. */
static void close_output_memory(AVFormatContext **output) {
    AVFormatContext *context = *output;
    if (!context) {
        return;
    }
    if (context->pb) {
        av_freep(&context->pb->buffer);
        avio_context_free(&context->pb);
    }
    avformat_free_context(context);
    *output = NULL;
}

/* ---- deadlines ----------------------------------------------------------- */

/* The deadline `timeout_ms` from now, in microseconds of
 * `av_gettime_relative`; a timeout too long to be a point in time is none. */
static int64_t deadline_after(int64_t timeout_ms) {
    int64_t now = av_gettime_relative();
    if (timeout_ms <= 0) {
        return now;
    }
    if (timeout_ms > (INT64_MAX - now) / 1000) {
        return INT64_MAX;
    }
    return now + timeout_ms * 1000;
}

/* Whether `deadline` has passed. */
static int past(const int64_t *deadline) {
    return av_gettime_relative() > *deadline;
}

/* FFmpeg's interrupt callback over a deadline (`opaque` points at it):
 * nonzero once it has passed. */
static int deadline_passed(void *opaque) {
    return past(opaque);
}

/* The failure of a call whose deadline passed. */
static int fail_deadline(const char *work) {
    return fail("%s ran past its deadline", work);
}

/* ---- AVIO over memory and over a file ------------------------------------ */

/* Both readers carry their call's deadline: a read after it fails with
 * AVERROR_EXIT, which ends any demuxer loop that keeps reading. */
typedef struct {
    const uint8_t *data;
    size_t size;
    size_t position;
    int64_t deadline;
} MemoryReader;

static int read_packet(void *opaque, uint8_t *target, int size) {
    MemoryReader *reader = opaque;
    if (size <= 0) {
        return 0;
    }
    if (past(&reader->deadline)) {
        return AVERROR_EXIT;
    }
    size_t available = reader->size - reader->position;
    size_t take = (size_t)size < available ? (size_t)size : available;
    if (take == 0) {
        return AVERROR_EOF;
    }
    memcpy(target, reader->data + reader->position, take);
    reader->position += take;
    return (int)take;
}

static int64_t seek_memory(void *opaque, int64_t offset, int whence) {
    MemoryReader *reader = opaque;
    int64_t base = 0;
    switch (whence & ~AVSEEK_FORCE) {
        case SEEK_SET:
            base = 0;
            break;
        case SEEK_CUR:
            base = (int64_t)reader->position;
            break;
        case SEEK_END:
            base = (int64_t)reader->size;
            break;
        case AVSEEK_SIZE:
            return (int64_t)reader->size;
        default:
            return AVERROR(EINVAL);
    }
    int64_t wanted = 0;
    if (!checked_add_i64(base, offset, &wanted) || wanted < 0 ||
        (uint64_t)wanted > reader->size) {
        return AVERROR(EINVAL);
    }
    reader->position = (size_t)wanted;
    return wanted;
}

/* Reads a file through its descriptor at the reader's own position, with
 * `pread`: the descriptor's offset, which another holder of the same open file
 * description may use, is never moved. */
typedef struct {
    int fd;
    int64_t size;
    int64_t position;
    int64_t deadline;
} FileReader;

static int read_file(void *opaque, uint8_t *target, int size) {
    FileReader *reader = opaque;
    if (size <= 0) {
        return 0;
    }
    if (past(&reader->deadline)) {
        return AVERROR_EXIT;
    }
    if (reader->position >= reader->size) {
        return AVERROR_EOF;
    }
    for (;;) {
        if (past(&reader->deadline)) {
            return AVERROR_EXIT;
        }
        ssize_t count = pread(reader->fd, target, (size_t)size, (off_t)reader->position);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count < 0) {
            return AVERROR(errno);
        }
        if (count == 0) {
            return AVERROR_EOF;
        }
        reader->position += count;
        return (int)count;
    }
}

static int64_t seek_file(void *opaque, int64_t offset, int whence) {
    FileReader *reader = opaque;
    int64_t base = 0;
    switch (whence & ~AVSEEK_FORCE) {
        case SEEK_SET:
            base = 0;
            break;
        case SEEK_CUR:
            base = reader->position;
            break;
        case SEEK_END:
            base = reader->size;
            break;
        case AVSEEK_SIZE:
            return reader->size;
        default:
            return AVERROR(EINVAL);
    }
    int64_t wanted = 0;
    if (!checked_add_i64(base, offset, &wanted) || wanted < 0 || wanted > reader->size) {
        return AVERROR(EINVAL);
    }
    reader->position = wanted;
    return wanted;
}

static void close_input(AVFormatContext **input);

/* Refuses every nested open a demuxer asks for: media read from memory or a
 * descriptor never names another file or URL the process may follow. */
static int refuse_nested_open(struct AVFormatContext *context, AVIOContext **pb,
                              const char *url, int flags, AVDictionary **options) {
    (void)context;
    (void)pb;
    (void)url;
    (void)flags;
    (void)options;
    return AVERROR(EPERM);
}

/* Opens an input read through `read` and `seek` over `opaque`, through the
 * demuxers `formats` names (FFmpeg's names, comma-separated), with FFmpeg's
 * interrupt callback checking `deadline`. The context keeps `opaque` and
 * `deadline`, which must outlive it. */
static int open_input(void *opaque, int (*read)(void *, uint8_t *, int),
                      int64_t (*seek)(void *, int64_t, int), AVFormatContext **input,
                      const char *formats, const int64_t *deadline) {
    if (!formats || !*formats) {
        return fail("an encoded media stream is opened without naming its demuxers");
    }
    uint8_t *io_buffer = av_malloc(IO_BLOCK);
    if (!io_buffer) {
        return fail("out of memory allocating a demuxer I/O buffer");
    }
    AVIOContext *io = avio_alloc_context(io_buffer, IO_BLOCK, 0, opaque, read, NULL, seek);
    if (!io) {
        av_free(io_buffer);
        return fail("out of memory allocating a demuxer I/O context");
    }
    AVFormatContext *context = avformat_alloc_context();
    if (!context) {
        av_freep(&io->buffer);
        avio_context_free(&io);
        return fail("out of memory allocating a demuxer context");
    }
    context->pb = io;
    context->flags |= AVFMT_FLAG_CUSTOM_IO;
    context->io_open = refuse_nested_open;
    context->format_whitelist = av_strdup(formats);
    if (!context->format_whitelist) {
        avformat_free_context(context);
        av_freep(&io->buffer);
        avio_context_free(&io);
        return fail("out of memory naming a demuxer whitelist");
    }
    context->interrupt_callback.callback = deadline_passed;
    context->interrupt_callback.opaque = (void *)deadline;

    int code = avformat_open_input(&context, NULL, NULL, NULL);
    if (code < 0) {
        /* avformat_open_input frees the context on failure. */
        av_freep(&io->buffer);
        avio_context_free(&io);
        return fail_averror("opening an encoded media stream", code);
    }
    code = avformat_find_stream_info(context, NULL);
    if (code < 0) {
        close_input(&context);
        return fail_averror("reading an encoded media stream's headers", code);
    }
    *input = context;
    return USV_OK;
}

/* Opens an input over `data` through the demuxers `formats` names, read
 * until `deadline`; see `open_input`. The reader keeps the pointer, so `data`
 * must outlive the context. */
static int open_input_memory(const uint8_t *data, size_t size,
                             AVFormatContext **input, MemoryReader *reader,
                             const char *formats, int64_t deadline) {
    reader->data = data;
    reader->size = size;
    reader->position = 0;
    reader->deadline = deadline;
    return open_input(reader, read_packet, seek_memory, input, formats, &reader->deadline);
}

/* Opens an input over the whole file `fd` reads, through the demuxers
 * `formats` names, read until `deadline`. */
static int open_input_file(int fd, AVFormatContext **input, FileReader *reader,
                           const char *formats, int64_t deadline) {
    struct stat facts;
    if (fstat(fd, &facts) != 0) {
        return fail("reading a media file's size: %s", strerror(errno));
    }
    reader->fd = fd;
    reader->size = (int64_t)facts.st_size;
    reader->position = 0;
    reader->deadline = deadline;
    return open_input(reader, read_file, seek_file, input, formats, &reader->deadline);
}

static void close_input(AVFormatContext **input) {
    AVFormatContext *context = *input;
    if (!context) {
        return;
    }
    if (context->pb) {
        av_freep(&context->pb->buffer);
        avio_context_free(&context->pb);
    }
    avformat_close_input(&context);
    *input = NULL;
}

/* ---- encoders ------------------------------------------------------------ */

/* Allocates a context of `settings`' encoder, carrying the encoder's own
 * option defaults. */
static int encoder_alloc(const UsvEncoder *settings, const AVCodec **codec,
                         AVCodecContext **context) {
    *codec = avcodec_find_encoder_by_name(settings->name);
    if (!*codec) {
        return fail_missing_codec(settings->name);
    }
    *context = avcodec_alloc_context3(*codec);
    if (!*context) {
        return fail("out of memory allocating the %s encoder", settings->name);
    }
    return USV_OK;
}

/* Opens `context`, whose stream parameters the caller set, with `settings`'
 * threads, bit rate and private options; `global_header` asks for the codec
 * headers in the stream parameters rather than in the packets. */
static int encoder_open(const UsvEncoder *settings, const AVCodec *codec,
                        AVCodecContext *context, int global_header) {
    context->thread_count = settings->threads;
    context->thread_type = FF_THREAD_SLICE;
    context->bit_rate = settings->bit_rate;
    if (global_header) {
        context->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    AVDictionary *options = NULL;
    int code = av_dict_parse_string(&options, settings->options, "=", ":", 0);
    if (code < 0) {
        av_dict_free(&options);
        return fail_averror("reading an encoder's options", code);
    }
    code = avcodec_open2(context, codec, &options);
    /* An option the encoder does not take is left in the dictionary, and an
     * encoder that silently ignored a stated option would not be the one the
     * crate declares. */
    const AVDictionaryEntry *unused = av_dict_iterate(options, NULL);
    if (code >= 0 && unused) {
        code = fail("the %s encoder does not take the option %s", settings->name, unused->key);
        av_dict_free(&options);
        return code;
    }
    av_dict_free(&options);
    if (code < 0) {
        return fail_averror(settings->name, code);
    }
    return USV_OK;
}

/* Opens `settings`' encoder for yuv420p frames of `width` x `height` at
 * `frame_rate`. */
static int open_video_encoder(const UsvEncoder *settings, int width, int height,
                              int frame_rate, int global_header,
                              const AVCodec **codec, AVCodecContext **context) {
    if (width <= 0 || height <= 0 || frame_rate <= 0) {
        return fail("video dimensions and frame rate must be positive");
    }
    int code = encoder_alloc(settings, codec, context);
    if (code != USV_OK) {
        return code;
    }
    (*context)->width = width;
    (*context)->height = height;
    (*context)->pix_fmt = AV_PIX_FMT_YUV420P;
    (*context)->time_base = (AVRational){1, frame_rate};
    (*context)->framerate = (AVRational){frame_rate, 1};
    return encoder_open(settings, *codec, *context, global_header);
}

/* Opens `settings`' encoder for stereo planar float samples at `rate`. */
static int open_audio_encoder(const UsvEncoder *settings, int rate, int global_header,
                              const AVCodec **codec, AVCodecContext **context) {
    if (rate <= 0) {
        return fail("an audio rate must be positive");
    }
    int code = encoder_alloc(settings, codec, context);
    if (code != USV_OK) {
        return code;
    }
    (*context)->sample_fmt = AV_SAMPLE_FMT_FLTP;
    (*context)->sample_rate = rate;
    av_channel_layout_default(&(*context)->ch_layout, USV_PCM_CHANNELS);
    (*context)->time_base = (AVRational){1, rate};
    return encoder_open(settings, *codec, *context, global_header);
}

/* Opens both serving encoders as the encodes below open them, for an MP4, so
 * that a runtime that lacks one, or cannot open it with the declared options,
 * fails here by name instead of on the first request. */
int usv_require_codecs(const UsvEncoder *video, const UsvEncoder *audio) {
    const AVCodec *codec = NULL;
    AVCodecContext *context = NULL;
    int code = open_video_encoder(video, USV_PROBE_WIDTH, USV_PROBE_HEIGHT,
                                  USV_PROBE_FPS, 1, &codec, &context);
    avcodec_free_context(&context);
    if (code != USV_OK) {
        return code;
    }
    code = open_audio_encoder(audio, USV_PROBE_AUDIO_RATE, 1, &codec, &context);
    avcodec_free_context(&context);
    return code;
}

/* ---- video units --------------------------------------------------------- */

typedef struct {
    AVCodecContext *context;
    struct SwsContext *scaler;
    const AVCodec *codec;
    AVFrame *frame;
    AVFrame *rgb;
    AVPacket *packet;
    AVFormatContext *output;
    AVStream *stream;
    Buffer buffer;
    int width;
    int height;
    int frame_rate;
} VideoEncoder;

static void video_encoder_free(VideoEncoder *encoder) {
    if (encoder->output) {
        close_output_memory(&encoder->output);
    }
    av_frame_free(&encoder->frame);
    av_frame_free(&encoder->rgb);
    av_packet_free(&encoder->packet);
    if (encoder->scaler) {
        sws_freeContext(encoder->scaler);
        encoder->scaler = NULL;
    }
    avcodec_free_context(&encoder->context);
    buffer_free(&encoder->buffer);
}

/* Creates the muxer's video stream from the encoder's parameters. */
static int video_encoder_stream(VideoEncoder *encoder) {
    AVCodecContext *context = encoder->context;
    AVStream *stream = avformat_new_stream(encoder->output, NULL);
    if (!stream) {
        return fail("creating the MP4 video stream failed");
    }
    stream->time_base = (AVRational){1, encoder->frame_rate};
    context->time_base = stream->time_base;
    int code = avcodec_parameters_from_context(stream->codecpar, context);
    if (code < 0) {
        return fail_averror("writing the video stream's parameters", code);
    }
    /* The muxer writes the sample durations from the stream's average frame
     * rate. */
    stream->avg_frame_rate = context->framerate;
    encoder->stream = stream;
    return USV_OK;
}

static int video_encoder_open(VideoEncoder *encoder, const UsvEncoder *settings,
                              int width, int height, int frame_rate) {
    encoder->width = width;
    encoder->height = height;
    encoder->frame_rate = frame_rate;
    int code = open_output_memory(&encoder->output, &encoder->buffer);
    if (code != USV_OK) {
        return code;
    }
    code = open_video_encoder(settings, width, height, frame_rate,
                              encoder->output->oformat->flags & AVFMT_GLOBALHEADER,
                              &encoder->codec, &encoder->context);
    if (code != USV_OK) {
        return code;
    }

    encoder->frame = av_frame_alloc();
    encoder->rgb = av_frame_alloc();
    encoder->packet = av_packet_alloc();
    if (!encoder->frame || !encoder->rgb || !encoder->packet) {
        return fail("out of memory allocating a video frame");
    }
    encoder->frame->format = AV_PIX_FMT_YUV420P;
    encoder->frame->width = width;
    encoder->frame->height = height;
    code = av_frame_get_buffer(encoder->frame, 0);
    if (code < 0) {
        return fail_averror("allocating a video frame", code);
    }

    /* The rgb24 to yuv420p conversion: a dynamic context whose thread count
     * and flags are set before the first frame, converted by sws_scale_frame.
     * Setting them on a context from sws_getContext would come too late: that
     * call already initialized the context with automatic threading. */
    encoder->scaler = sws_alloc_context();
    if (!encoder->scaler) {
        return fail("creating the rgb24 to yuv420p scaler failed");
    }
    if (av_opt_set_int(encoder->scaler, "threads", settings->threads, 0) < 0) {
        return fail("setting the scaler's thread count failed");
    }
    encoder->scaler->flags = SWS_BILINEAR;
    encoder->rgb->format = AV_PIX_FMT_RGB24;
    encoder->rgb->width = width;
    encoder->rgb->height = height;
    encoder->rgb->colorspace = AVCOL_SPC_UNSPECIFIED;
    encoder->rgb->color_range = AVCOL_RANGE_UNSPECIFIED;
    encoder->frame->colorspace = AVCOL_SPC_UNSPECIFIED;
    encoder->frame->color_range = AVCOL_RANGE_UNSPECIFIED;

    if (video_encoder_stream(encoder) != USV_OK) {
        return USV_ERROR;
    }
    code = avformat_write_header(encoder->output, NULL);
    if (code < 0) {
        return fail_averror("writing the MP4 header", code);
    }
    return USV_OK;
}

static int video_encoder_write_packets(VideoEncoder *encoder, const int64_t *deadline) {
    for (;;) {
        if (past(deadline)) {
            return fail_deadline("encoding a video unit");
        }
        int code = avcodec_receive_packet(encoder->context, encoder->packet);
        if (code == AVERROR(EAGAIN) || code == AVERROR_EOF) {
            return USV_OK;
        }
        if (code < 0) {
            return fail_averror("encoding a video frame", code);
        }
        encoder->packet->stream_index = encoder->stream->index;
        /* The encoder emits in its own time base; the muxer may have chosen
         * another one when it wrote the header (movenc gives the video track a
         * 12288 tick timescale), so the packet is rebased before it is muxed. */
        av_packet_rescale_ts(encoder->packet, encoder->context->time_base,
                             encoder->stream->time_base);
        code = av_interleaved_write_frame(encoder->output, encoder->packet);
        av_packet_unref(encoder->packet);
        if (code < 0) {
            return fail_averror("muxing a video packet", code);
        }
    }
}

static int video_encoder_send(VideoEncoder *encoder, const uint8_t *rgb24,
                              int64_t index, const int64_t *deadline) {
    int code = av_frame_make_writable(encoder->frame);
    if (code < 0) {
        return fail_averror("making a video frame writable", code);
    }
    /* The input is one contiguous RGB24 frame; the dynamic scaler reads the
     * frame properties and writes the allocated yuv420p frame. */
    encoder->rgb->data[0] = (uint8_t *)rgb24;
    encoder->rgb->linesize[0] = encoder->width * 3;
    code = sws_scale_frame(encoder->scaler, encoder->frame, encoder->rgb);
    if (code < 0) {
        return fail_averror("converting rgb24 to yuv420p", code);
    }
    encoder->frame->pts = index;
    code = avcodec_send_frame(encoder->context, encoder->frame);
    if (code < 0) {
        return fail_averror("sending a video frame to libx264", code);
    }
    return video_encoder_write_packets(encoder, deadline);
}

int usv_encode_video_unit(const UsvEncoder *settings, const uint8_t *rgb24,
                          int frames, int width, int height, int frame_rate,
                          size_t max_output_bytes, int64_t timeout_ms, uint8_t **data,
                          size_t *size) {
    *data = NULL;
    *size = 0;
    if (!rgb24 || frames < 1 || width <= 0 || height <= 0 || frame_rate <= 0 ||
        width > INT_MAX / 3 || max_output_bytes == 0) {
        return fail_invalid("video capture has invalid RGB24 dimensions");
    }
    size_t row_bytes = 0;
    size_t frame_bytes = 0;
    if (!checked_mul_size((size_t)width, 3, &row_bytes) ||
        !checked_mul_size(row_bytes, (size_t)height, &frame_bytes)) {
        return fail_invalid("video capture frame byte size overflows");
    }
    int64_t deadline = deadline_after(timeout_ms);
    VideoEncoder encoder;
    memset(&encoder, 0, sizeof(encoder));
    encoder.buffer.max_bytes = max_output_bytes;
    int code = video_encoder_open(&encoder, settings, width, height, frame_rate);
    if (code != USV_OK) {
        video_encoder_free(&encoder);
        return code;
    }
    for (int index = 0; index < frames; index++) {
        if (past(&deadline)) {
            video_encoder_free(&encoder);
            return fail_deadline("encoding a video unit");
        }
        if (video_encoder_send(&encoder, rgb24 + (size_t)index * frame_bytes,
                               index, &deadline) != USV_OK) {
            video_encoder_free(&encoder);
            return USV_ERROR;
        }
    }
    code = avcodec_send_frame(encoder.context, NULL);
    if (code < 0 && code != AVERROR_EOF) {
        video_encoder_free(&encoder);
        return fail_averror("flushing libx264", code);
    }
    if (video_encoder_write_packets(&encoder, &deadline) != USV_OK) {
        video_encoder_free(&encoder);
        return USV_ERROR;
    }
    code = av_write_trailer(encoder.output);
    if (code < 0) {
        video_encoder_free(&encoder);
        return fail_averror("writing the MP4 trailer", code);
    }
    avio_flush(encoder.output->pb);
    if (encoder.buffer.size == 0) {
        video_encoder_free(&encoder);
        return fail("the video encoder wrote no MP4 bytes");
    }
    *data = encoder.buffer.data;
    *size = encoder.buffer.size;
    encoder.buffer.data = NULL;
    encoder.buffer.size = 0;
    encoder.buffer.capacity = 0;
    video_encoder_free(&encoder);
    return USV_OK;
}

/* ---- audio tracks -------------------------------------------------------- */

typedef struct {
    AVCodecContext *context;
    AVFrame *frame;
    AVPacket *packet;
    AVFormatContext *output;
    AVStream *stream;
    Buffer buffer;
    int rate;
} AudioEncoder;

static void audio_encoder_free(AudioEncoder *encoder) {
    if (encoder->output) {
        close_output_memory(&encoder->output);
    }
    av_frame_free(&encoder->frame);
    av_packet_free(&encoder->packet);
    avcodec_free_context(&encoder->context);
    buffer_free(&encoder->buffer);
}

static int audio_encoder_open(AudioEncoder *encoder, const UsvEncoder *settings, int rate) {
    encoder->rate = rate;
    int code = open_output_memory(&encoder->output, &encoder->buffer);
    if (code != USV_OK) {
        return code;
    }
    const AVCodec *codec = NULL;
    code = open_audio_encoder(settings, rate,
                              encoder->output->oformat->flags & AVFMT_GLOBALHEADER,
                              &codec, &encoder->context);
    if (code != USV_OK) {
        return code;
    }
    AVCodecContext *context = encoder->context;
    if (context->frame_size <= 0) {
        return fail("the %s encoder declared no frame size", settings->name);
    }

    AVStream *stream = avformat_new_stream(encoder->output, NULL);
    if (!stream) {
        return fail("creating the MP4 audio stream failed");
    }
    stream->time_base = context->time_base;
    code = avcodec_parameters_from_context(stream->codecpar, context);
    if (code < 0) {
        return fail_averror("writing the audio stream's parameters", code);
    }
    encoder->stream = stream;

    encoder->frame = av_frame_alloc();
    encoder->packet = av_packet_alloc();
    if (!encoder->frame || !encoder->packet) {
        return fail("out of memory allocating an audio frame");
    }
    encoder->frame->format = AV_SAMPLE_FMT_FLTP;
    encoder->frame->sample_rate = rate;
    av_channel_layout_default(&encoder->frame->ch_layout, USV_PCM_CHANNELS);
    encoder->frame->nb_samples = context->frame_size;
    code = av_frame_get_buffer(encoder->frame, 0);
    if (code < 0) {
        return fail_averror("allocating an audio frame", code);
    }
    code = avformat_write_header(encoder->output, NULL);
    if (code < 0) {
        return fail_averror("writing the AAC MP4 header", code);
    }
    return USV_OK;
}

static int audio_encoder_write_packets(AudioEncoder *encoder, const int64_t *deadline) {
    for (;;) {
        if (past(deadline)) {
            return fail_deadline("encoding an audio track");
        }
        int code = avcodec_receive_packet(encoder->context, encoder->packet);
        if (code == AVERROR(EAGAIN) || code == AVERROR_EOF) {
            return USV_OK;
        }
        if (code < 0) {
            return fail_averror("encoding audio", code);
        }
        encoder->packet->stream_index = encoder->stream->index;
        /* Same rebase as the video path: the muxer owns the track's time base
         * once the header is written. */
        av_packet_rescale_ts(encoder->packet, encoder->context->time_base,
                             encoder->stream->time_base);
        code = av_interleaved_write_frame(encoder->output, encoder->packet);
        av_packet_unref(encoder->packet);
        if (code < 0) {
            return fail_averror("muxing an audio packet", code);
        }
    }
}

/* Sends `samples` interleaved int16 stereo samples at `offset`. The encoder
 * frames hold `frame_size` samples; each int16 sample becomes the encoder's
 * planar float by the factor 1/32768, which is exact. */
static int audio_encoder_send(AudioEncoder *encoder, const int16_t *pcm,
                              int64_t offset, int samples, const int64_t *deadline) {
    int code = av_frame_make_writable(encoder->frame);
    if (code < 0) {
        return fail_averror("making an audio frame writable", code);
    }
    int channels = encoder->frame->ch_layout.nb_channels;
    int frame_samples = encoder->frame->nb_samples;
    for (int channel = 0; channel < channels; channel++) {
        float *plane = (float *)encoder->frame->data[channel];
        for (int sample = 0; sample < frame_samples; sample++) {
            int64_t at = offset + sample;
            if (at < samples) {
                plane[sample] =
                    (float)pcm[at * channels + channel] / 32768.0f;
            } else {
                plane[sample] = 0.0f;
            }
        }
    }
    encoder->frame->pts = offset;
    code = avcodec_send_frame(encoder->context, encoder->frame);
    if (code < 0) {
        return fail_averror("sending an audio frame to the AAC encoder", code);
    }
    return audio_encoder_write_packets(encoder, deadline);
}

int usv_encode_audio_track(const UsvEncoder *settings, const int16_t *pcm,
                           int samples, int rate, size_t max_output_bytes, int64_t timeout_ms,
                           uint8_t **data, size_t *size) {
    *data = NULL;
    *size = 0;
    if (samples < 1 || !pcm || max_output_bytes == 0) {
        return fail_invalid("an audio track needs at least one sample");
    }
    int64_t deadline = deadline_after(timeout_ms);
    AudioEncoder encoder;
    memset(&encoder, 0, sizeof(encoder));
    encoder.buffer.max_bytes = max_output_bytes;
    int code = audio_encoder_open(&encoder, settings, rate);
    if (code != USV_OK) {
        audio_encoder_free(&encoder);
        return code;
    }
    int frame_samples = encoder.context->frame_size;
    for (int64_t offset = 0; offset < samples; offset += frame_samples) {
        if (past(&deadline)) {
            audio_encoder_free(&encoder);
            return fail_deadline("encoding an audio track");
        }
        if (audio_encoder_send(&encoder, pcm, offset, samples, &deadline) != USV_OK) {
            audio_encoder_free(&encoder);
            return USV_ERROR;
        }
    }
    code = avcodec_send_frame(encoder.context, NULL);
    if (code < 0 && code != AVERROR_EOF) {
        audio_encoder_free(&encoder);
        return fail_averror("flushing the AAC encoder", code);
    }
    if (audio_encoder_write_packets(&encoder, &deadline) != USV_OK) {
        audio_encoder_free(&encoder);
        return USV_ERROR;
    }
    code = av_write_trailer(encoder.output);
    if (code < 0) {
        audio_encoder_free(&encoder);
        return fail_averror("writing the AAC MP4 trailer", code);
    }
    avio_flush(encoder.output->pb);
    if (encoder.buffer.size == 0) {
        audio_encoder_free(&encoder);
        return fail("the audio encoder wrote no MP4 bytes");
    }
    *data = encoder.buffer.data;
    *size = encoder.buffer.size;
    encoder.buffer.data = NULL;
    encoder.buffer.size = 0;
    encoder.buffer.capacity = 0;
    audio_encoder_free(&encoder);
    return USV_OK;
}

/* ---- MP4 assembly -------------------------------------------------------- */

typedef struct UsvMuxer UsvMuxer;

struct UsvMuxer {
    AVFormatContext *output;
    AVStream *video;
    AVStream *audio;
    Buffer buffer;
};

/* Adds an output stream whose parameters match `input`'s stream `index`: a
 * new stream with the template's codec, the template's parameters
 * round-tripped through a codec context (so the output stream holds that
 * codec's parameters), the codec tag reset for remuxing, and the template's
 * time base on the stream and the context. The template's start time,
 * duration, disposition, metadata and stream id are not copied: the muxer
 * numbers the tracks and derives the rest. */
static int muxer_template_stream(UsvMuxer *muxer, AVFormatContext *input,
                                 int index, AVStream **stream) {
    AVStream *source = input->streams[index];
    const AVCodec *codec = avcodec_find_encoder(source->codecpar->codec_id);
    if (!codec) {
        codec = avcodec_find_decoder(source->codecpar->codec_id);
    }
    AVStream *target = avformat_new_stream(muxer->output, codec);
    if (!target) {
        return fail("creating an MP4 stream failed");
    }
    AVCodecContext *context = avcodec_alloc_context3(codec);
    if (!context) {
        return fail("out of memory copying a stream's parameters");
    }
    int code = avcodec_parameters_to_context(context, source->codecpar);
    if (code < 0) {
        avcodec_free_context(&context);
        return fail_averror("reading a stream's parameters", code);
    }
    context->codec_tag = 0;
    target->time_base = source->time_base;
    context->time_base = source->time_base;
    code = avcodec_parameters_from_context(target->codecpar, context);
    avcodec_free_context(&context);
    if (code < 0) {
        return fail_averror("writing a stream's parameters", code);
    }
    *stream = target;
    return USV_OK;
}

/* The first stream of `type` in stream-index order, never the stream a
 * quality search would prefer: a file with several tracks of one type is read
 * and muxed by its first one. */
static int first_stream_of_type(AVFormatContext *input, enum AVMediaType type) {
    for (unsigned i = 0; i < input->nb_streams; i++) {
        if (input->streams[i]->codecpar->codec_type == type) {
            return (int)i;
        }
    }
    return -1;
}

/* The first video stream that is not cover art: the stream a condition video's
 * probe describes and its decode reads. */
static int first_video_stream(AVFormatContext *input) {
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
            return (int)i;
        }
    }
    return -1;
}

int usv_mux_open(const uint8_t *first_unit, size_t first_size,
                 const uint8_t *audio_template, size_t audio_size, const char *formats,
                 size_t max_output_bytes, int64_t timeout_ms, UsvMuxer **muxer_out) {
    if (max_output_bytes == 0) {
        return fail_invalid("media mux output limit must be positive");
    }
    int64_t deadline = deadline_after(timeout_ms);
    UsvMuxer *muxer = calloc(1, sizeof(UsvMuxer));
    if (!muxer) {
        return fail("out of memory allocating an MP4 assembly");
    }
    muxer->buffer.max_bytes = max_output_bytes;
    MemoryReader reader;
    AVFormatContext *unit = NULL;
    AVFormatContext *track = NULL;
    int code = open_output_memory(&muxer->output, &muxer->buffer);
    if (code != USV_OK) {
        goto fail;
    }
    code = open_input_memory(first_unit, first_size, &unit, &reader, formats, deadline);
    if (code != USV_OK) {
        goto fail;
    }
    int index = first_stream_of_type(unit, AVMEDIA_TYPE_VIDEO);
    if (index < 0) {
        code = fail_invalid("an encoded media unit has no video");
        goto fail;
    }
    if (muxer_template_stream(muxer, unit, index, &muxer->video) != USV_OK) {
        code = USV_ERROR;
        goto fail;
    }
    close_input(&unit);

    code = open_input_memory(audio_template, audio_size, &track, &reader, formats, deadline);
    if (code != USV_OK) {
        goto fail;
    }
    index = first_stream_of_type(track, AVMEDIA_TYPE_AUDIO);
    if (index < 0) {
        code = fail_invalid("an encoded audio track has no audio");
        goto fail;
    }
    if (muxer_template_stream(muxer, track, index, &muxer->audio) != USV_OK) {
        code = USV_ERROR;
        goto fail;
    }
    close_input(&track);

    code = avformat_write_header(muxer->output, NULL);
    if (code < 0) {
        code = fail_averror("writing the assembled MP4's header", code);
        goto fail;
    }
    *muxer_out = muxer;
    return USV_OK;

fail:
    close_input(&unit);
    close_input(&track);
    if (muxer->output) {
        close_output_memory(&muxer->output);
    }
    buffer_free(&muxer->buffer);
    free(muxer);
    return code;
}

/* Copies every packet of `input`'s stream `index` into `target`, shifted by
 * `offset` in the stream's time base, until `deadline`. A zero packet
 * duration counts one tick. Returns the decode time after the last packet. */
static int mux_stream(UsvMuxer *muxer, AVFormatContext *input, int index,
                      AVStream *target, int64_t offset, int64_t *last,
                      const int64_t *deadline) {
    AVPacket *packet = av_packet_alloc();
    if (!packet) {
        return fail("out of memory allocating a packet");
    }
    int64_t end = offset;
    int code = USV_OK;
    for (;;) {
        if (past(deadline)) {
            code = fail_deadline("muxing an encoded stream");
            break;
        }
        int status = av_read_frame(input, packet);
        if (status == AVERROR_EOF) {
            break;
        }
        if (status < 0) {
            fail_averror("reading an encoded stream", status);
            code = USV_ERROR;
            break;
        }
        if (packet->stream_index != index) {
            av_packet_unref(packet);
            continue;
        }
        /* A packet without a decode timestamp is the demuxer's flush packet:
         * it has no timeline position to shift, and is not muxed. */
        if (packet->dts == AV_NOPTS_VALUE) {
            av_packet_unref(packet);
            continue;
        }
        int64_t raw_pts = packet->pts == AV_NOPTS_VALUE ? 0 : packet->pts;
        int64_t shifted_pts = 0;
        int64_t shifted_dts = 0;
        if (!checked_add_i64(raw_pts, offset, &shifted_pts) ||
            !checked_add_i64(packet->dts, offset, &shifted_dts)) {
            av_packet_unref(packet);
            code = fail_invalid("assembled packet timestamp overflows");
            break;
        }
        packet->pts = shifted_pts;
        packet->dts = shifted_dts;
        packet->stream_index = target->index;
        if (last) {
            int64_t duration = packet->duration ? packet->duration : 1;
            int64_t packet_end = 0;
            if (!checked_add_i64(packet->dts, duration, &packet_end)) {
                av_packet_unref(packet);
                code = fail_invalid("assembled packet end timestamp overflows");
                break;
            }
            if (packet_end > end) {
                end = packet_end;
            }
        }
        status = av_interleaved_write_frame(muxer->output, packet);
        av_packet_unref(packet);
        if (status < 0) {
            fail_averror("muxing an assembled packet", status);
            code = USV_ERROR;
            break;
        }
    }
    av_packet_free(&packet);
    if (last) {
        *last = end;
    }
    return code;
}

int usv_mux_append(UsvMuxer *muxer, const uint8_t *unit, size_t size, int64_t offset,
                   const char *formats, int64_t timeout_ms, int64_t *next) {
    MemoryReader reader;
    AVFormatContext *input = NULL;
    int code = open_input_memory(unit, size, &input, &reader, formats, deadline_after(timeout_ms));
    if (code != USV_OK) {
        return code;
    }
    int index = first_stream_of_type(input, AVMEDIA_TYPE_VIDEO);
    if (index < 0) {
        close_input(&input);
        return fail_invalid("an encoded media unit has no video");
    }
    /* Every unit of one request is encoded at the request's resolution; a unit of
     * another raster would either misalign the rows or change the stream's
     * resolution mid-container, so it fails the request here. */
    AVCodecParameters *parameters = input->streams[index]->codecpar;
    int width = parameters->width;
    int height = parameters->height;
    int expected_width = muxer->video->codecpar->width;
    int expected_height = muxer->video->codecpar->height;
    if (width != expected_width || height != expected_height) {
        close_input(&input);
        return fail_invalid(
            "an encoded media unit is %dx%d, the request's resolution is %dx%d",
            width, height, expected_width, expected_height);
    }
    code = mux_stream(muxer, input, index, muxer->video, offset, next, &reader.deadline);
    close_input(&input);
    return code;
}

int usv_mux_finish(UsvMuxer *muxer, const uint8_t *audio, size_t size, const char *formats,
                   int64_t timeout_ms, uint8_t **data, size_t *out_size) {
    MemoryReader reader;
    AVFormatContext *input = NULL;
    int code = open_input_memory(audio, size, &input, &reader, formats, deadline_after(timeout_ms));
    if (code != USV_OK) {
        return code;
    }
    int index = first_stream_of_type(input, AVMEDIA_TYPE_AUDIO);
    if (index < 0) {
        close_input(&input);
        return fail_invalid("an encoded audio track has no audio");
    }
    code = mux_stream(muxer, input, index, muxer->audio, 0, NULL, &reader.deadline);
    close_input(&input);
    if (code != USV_OK) {
        return code;
    }
    code = av_write_trailer(muxer->output);
    if (code < 0) {
        return fail_averror("writing the assembled MP4's trailer", code);
    }
    avio_flush(muxer->output->pb);
    *data = muxer->buffer.data;
    *out_size = muxer->buffer.size;
    muxer->buffer.data = NULL;
    muxer->buffer.size = 0;
    muxer->buffer.capacity = 0;
    return USV_OK;
}

void usv_mux_close(UsvMuxer *muxer) {
    if (!muxer) {
        return;
    }
    if (muxer->output) {
        close_output_memory(&muxer->output);
    }
    buffer_free(&muxer->buffer);
    free(muxer);
}

/* ---- audio decoding ------------------------------------------------------ */

/* Appends one converted chunk of every output channel to that channel's
 * plane, or only increments `*counted` when `planes == NULL` (count-only probe).
 * A track that would hold more than `max_samples` samples per channel fails as
 * invalid media before its planes grow past it. */
static int record_audio_samples(Buffer *planes, int channels, uint8_t **converted,
                                int samples, int64_t max_samples, int64_t *counted) {
    if (samples <= 0) {
        return USV_OK;
    }
    if (samples > max_samples - *counted) {
        return fail_invalid("an audio track decodes to more than %lld samples per channel",
                            (long long)max_samples);
    }
    if (planes) {
        size_t bytes = 0;
        if (!checked_mul_size((size_t)samples, sizeof(float), &bytes)) {
            return fail("converted audio sample byte count overflows");
        }
        for (int channel = 0; channel < channels; channel++) {
            if (buffer_append(&planes[channel], converted[channel], bytes) != USV_OK) {
                return USV_ERROR;
            }
        }
    }
    *counted += samples;
    return USV_OK;
}

/* Drains all buffered delay samples from `resampler` before it is freed or
 * replaced on a mid-stream format change. */
static int flush_resampler(SwrContext *resampler, Buffer *planes, int out_channels,
                           int64_t max_samples, int64_t *counted, const int64_t *deadline) {
    if (!resampler) {
        return USV_OK;
    }
    for (;;) {
        if (past(deadline)) {
            return fail_deadline("flushing an audio converter");
        }
        int capacity = swr_get_out_samples(resampler, 0);
        if (capacity <= 0) {
            return USV_OK;
        }
        uint8_t **scratch = NULL;
        int status = av_samples_alloc_array_and_samples(
            &scratch, NULL, out_channels, capacity, AV_SAMPLE_FMT_FLTP, 0);
        if (status < 0) {
            return fail_averror("allocating flushed audio samples", status);
        }
        int converted = swr_convert(resampler, scratch, capacity, NULL, 0);
        if (converted < 0) {
            av_freep(&scratch[0]);
            av_freep(&scratch);
            return fail_averror("flushing the audio converter", converted);
        }
        int recorded = record_audio_samples(planes, out_channels, scratch, converted,
                                            max_samples, counted);
        av_freep(&scratch[0]);
        av_freep(&scratch);
        if (recorded != USV_OK) {
            return recorded;
        }
        if (converted <= 0) {
            return USV_OK;
        }
    }
}

/* Converts one decoded audio frame, lazily recreating `resampler` (after
 * flushing any delayed samples from the previous configuration) when a
 * mid-stream format change occurs (e.g., HE-AAC enabling SBR). */
static int convert_audio_frame(const AVFrame *frame, SwrContext **resampler,
                               const AVChannelLayout *out_layout, int out_rate,
                               int out_channels, AVChannelLayout *in_layout,
                               int *in_rate, enum AVSampleFormat *in_format,
                               Buffer *planes, int64_t max_samples, int64_t *counted,
                               const int64_t *deadline) {
    if (frame->ch_layout.nb_channels < 1) {
        return USV_OK;
    }
    int frame_rate = frame->sample_rate > 0 ? frame->sample_rate : out_rate;
    if (!*resampler || frame_rate != *in_rate || frame->format != *in_format ||
        av_channel_layout_compare(&frame->ch_layout, in_layout) != 0) {
        if (*resampler) {
            int flushed = flush_resampler(*resampler, planes, out_channels, max_samples,
                                          counted, deadline);
            if (flushed != USV_OK) {
                return flushed;
            }
            swr_free(resampler);
        }
        av_channel_layout_uninit(in_layout);
        int status = av_channel_layout_copy(in_layout, &frame->ch_layout);
        if (status < 0) {
            return fail_averror("copying audio input channel layout", status);
        }
        *in_rate = frame_rate;
        *in_format = frame->format;
        status = swr_alloc_set_opts2(resampler, out_layout, AV_SAMPLE_FMT_FLTP, out_rate,
                                     in_layout, *in_format, *in_rate, 0, NULL);
        if (status < 0 || !*resampler) {
            return fail_averror("creating the audio sample converter",
                                status < 0 ? status : AVERROR(ENOMEM));
        }
        status = swr_init(*resampler);
        if (status < 0) {
            return fail_averror("initializing the audio sample converter", status);
        }
    }
    int capacity = swr_get_out_samples(*resampler, frame->nb_samples);
    if (capacity <= 0) {
        return fail("the audio converter allocated no samples");
    }
    uint8_t **scratch = NULL;
    int status = av_samples_alloc_array_and_samples(
        &scratch, NULL, out_channels, capacity, AV_SAMPLE_FMT_FLTP, 0);
    if (status < 0) {
        return fail_averror("allocating converted audio samples", status);
    }
    int converted = swr_convert(*resampler, scratch, capacity,
                                (const uint8_t **)frame->extended_data, frame->nb_samples);
    if (converted < 0) {
        av_freep(&scratch[0]);
        av_freep(&scratch);
        return fail_averror("converting decoded audio", converted);
    }
    int recorded = record_audio_samples(planes, out_channels, scratch, converted,
                                        max_samples, counted);
    av_freep(&scratch[0]);
    av_freep(&scratch);
    return recorded;
}

/* Shared implementation for `usv_decode_audio` (when `planar != NULL`) and
 * `usv_count_audio_samples` (when `planar == NULL`, skipping PCM accumulation). */
static int decode_audio_inner(const uint8_t *data, size_t size, const char *formats,
                              int64_t max_samples, int decoder_threads, size_t max_output_bytes,
                              int64_t timeout_ms, int *rate, int *channels, float **planar,
                              int64_t *samples) {
    *rate = 0;
    *channels = 0;
    *samples = 0;
    if (planar) {
        *planar = NULL;
        if (max_output_bytes == 0) {
            return fail_invalid("audio decode output limit must be positive");
        }
    }
    if (decoder_threads < 1) {
        decoder_threads = 1;
    }
    MemoryReader reader;
    AVFormatContext *input = NULL;
    int code = open_input_memory(data, size, &input, &reader, formats, deadline_after(timeout_ms));
    if (code != USV_OK) {
        return code;
    }
    int index = first_stream_of_type(input, AVMEDIA_TYPE_AUDIO);
    const AVCodec *decoder = index < 0
                                 ? NULL
                                 : avcodec_find_decoder(
                                       input->streams[index]->codecpar->codec_id);
    if (index < 0 || !decoder) {
        close_input(&input);
        return fail_invalid("an audio condition carries no audio stream");
    }
    AVCodecContext *context = avcodec_alloc_context3(decoder);
    AVFrame *frame = av_frame_alloc();
    AVPacket *packet = av_packet_alloc();
    SwrContext *resampler = NULL;
    Buffer channel_planes[USV_PCM_CHANNELS];
    Buffer concatenated;
    memset(channel_planes, 0, sizeof(channel_planes));
    memset(&concatenated, 0, sizeof(concatenated));
    for (int channel = 0; channel < USV_PCM_CHANNELS; channel++) {
        channel_planes[channel].max_bytes = max_output_bytes;
    }
    concatenated.max_bytes = max_output_bytes;
    Buffer *target_planes = planar ? channel_planes : NULL;
    AVChannelLayout out_layout;
    memset(&out_layout, 0, sizeof(out_layout));
    AVChannelLayout in_layout;
    memset(&in_layout, 0, sizeof(in_layout));
    int in_rate = 0;
    enum AVSampleFormat in_format = AV_SAMPLE_FMT_NONE;
    int out_rate = 0;
    int out_channels = 0;
    int64_t total_samples = 0;
    int input_open = 0;

    if (!context || !frame || !packet) {
        code = fail("out of memory allocating an audio decoder");
        goto done;
    }
    code = avcodec_parameters_to_context(context, input->streams[index]->codecpar);
    if (code < 0) {
        code = fail_averror("reading the audio stream's parameters", code);
        goto done;
    }
    context->thread_count = decoder_threads;
    code = avcodec_open2(context, decoder, NULL);
    if (code < 0) {
        code = fail_averror("opening the audio decoder", code);
        goto done;
    }
    input_open = 1;

    /* The output parameters are the stream's declared ones, which is what
     * read_audio expects. */
    out_rate = context->sample_rate;
    code = av_channel_layout_copy(&out_layout, &context->ch_layout);
    if (code < 0) {
        code = fail_averror("copying audio output channel layout", code);
        goto done;
    }
    out_channels = out_layout.nb_channels;
    if (out_rate <= 0 || out_channels < 1 || out_channels > USV_PCM_CHANNELS) {
        code = fail_invalid(
            "an audio condition's stream declares %d channels at %d Hz, "
            "which a condition track cannot carry",
            out_channels, out_rate);
        goto done;
    }

    for (;;) {
        if (past(&reader.deadline)) {
            code = fail_deadline("decoding an audio stream");
            goto done;
        }
        int status = av_read_frame(input, packet);
        if (status == AVERROR_EOF) {
            break;
        }
        if (status < 0) {
            code = fail_averror("reading an audio stream", status);
            goto done;
        }
        if (packet->stream_index != index) {
            av_packet_unref(packet);
            continue;
        }
        for (;;) {
            if (past(&reader.deadline)) {
                av_packet_unref(packet);
                code = fail_deadline("decoding an audio stream");
                goto done;
            }
            int sent = avcodec_send_packet(context, packet);
            if (sent < 0 && sent != AVERROR(EAGAIN)) {
                av_packet_unref(packet);
                code = fail_averror("decoding an audio packet", sent);
                goto done;
            }
            for (;;) {
                if (past(&reader.deadline)) {
                    av_packet_unref(packet);
                    code = fail_deadline("decoding an audio stream");
                    goto done;
                }
                status = avcodec_receive_frame(context, frame);
                if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) {
                    break;
                }
                if (status < 0) {
                    av_packet_unref(packet);
                    code = fail_averror("receiving a decoded audio frame", status);
                    goto done;
                }
                int converted = convert_audio_frame(
                    frame, &resampler, &out_layout, out_rate, out_channels,
                    &in_layout, &in_rate, &in_format, target_planes, max_samples,
                    &total_samples, &reader.deadline);
                av_frame_unref(frame);
                if (converted != USV_OK) {
                    av_packet_unref(packet);
                    code = converted;
                    goto done;
                }
            }
            if (sent != AVERROR(EAGAIN)) {
                break;
            }
        }
        av_packet_unref(packet);
    }

    /* Flush the decoder's remaining frames, then the converter's delay. */
    int flush_sent = avcodec_send_packet(context, NULL);
    if (flush_sent < 0 && flush_sent != AVERROR_EOF) {
        code = fail_averror("flushing the audio decoder", flush_sent);
        goto done;
    }
    for (;;) {
        if (past(&reader.deadline)) {
            code = fail_deadline("flushing an audio decoder");
            goto done;
        }
        int status = avcodec_receive_frame(context, frame);
        if (status == AVERROR_EOF || status == AVERROR(EAGAIN)) {
            break;
        }
        if (status < 0) {
            code = fail_averror("flushing the audio decoder", status);
            goto done;
        }
        int converted = convert_audio_frame(
            frame, &resampler, &out_layout, out_rate, out_channels,
            &in_layout, &in_rate, &in_format, target_planes, max_samples,
            &total_samples, &reader.deadline);
        av_frame_unref(frame);
        if (converted != USV_OK) {
            code = converted;
            goto done;
        }
    }
    code = flush_resampler(resampler, target_planes, out_channels, max_samples,
                           &total_samples, &reader.deadline);
    if (code != USV_OK) {
        goto done;
    }

    if (!input_open || out_channels < 1 || out_rate <= 0 || total_samples == 0) {
        code = fail_invalid("an audio stream decoded to no samples");
        goto done;
    }
    if (planar) {
        size_t plane_samples = channel_planes[0].size / sizeof(float);
        if (plane_samples == 0) {
            code = fail_invalid("an audio stream decoded to no samples");
            goto done;
        }
        for (int channel = 1; channel < out_channels; channel++) {
            if (channel_planes[channel].size / sizeof(float) != plane_samples) {
                code = fail("the audio channels decoded to different lengths");
                goto done;
            }
        }
        for (int channel = 0; channel < out_channels; channel++) {
            if (buffer_append(&concatenated, channel_planes[channel].data,
                              channel_planes[channel].size) != USV_OK) {
                code = USV_ERROR;
                goto done;
            }
        }
        *planar = (float *)concatenated.data;
        concatenated.data = NULL;
        concatenated.size = 0;
        concatenated.capacity = 0;
    }
    *rate = out_rate;
    *channels = out_channels;
    *samples = total_samples;
    code = USV_OK;

done:
    for (int channel = 0; channel < USV_PCM_CHANNELS; channel++) {
        buffer_free(&channel_planes[channel]);
    }
    buffer_free(&concatenated);
    av_channel_layout_uninit(&in_layout);
    av_channel_layout_uninit(&out_layout);
    if (resampler) {
        swr_free(&resampler);
    }
    av_packet_free(&packet);
    av_frame_free(&frame);
    avcodec_free_context(&context);
    close_input(&input);
    return code;
}

int usv_decode_audio(const uint8_t *data, size_t size, const char *formats,
                     int64_t max_samples, int decoder_threads, size_t max_output_bytes,
                     int64_t timeout_ms, int *rate, int *channels, float **planar,
                     int64_t *samples) {
    return decode_audio_inner(data, size, formats, max_samples, decoder_threads, max_output_bytes,
                              timeout_ms, rate, channels, planar, samples);
}

int usv_count_audio_samples(const uint8_t *data, size_t size, const char *formats,
                            int64_t max_samples, int decoder_threads, int64_t timeout_ms,
                            int *rate, int *channels, int64_t *samples) {
    return decode_audio_inner(data, size, formats, max_samples, decoder_threads, 0, timeout_ms,
                              rate, channels, NULL, samples);
}

/* ---- media probing ------------------------------------------------------- */

/* What a probe reports of one media file: its demuxer, its first video
 * stream that is not cover art, and its first audio stream. */
typedef struct {
    char format_name[128];
    int has_video;
    char video_codec[32];
    char pixel_format[32];
    int width;
    int height;
    int sample_aspect_num;
    int sample_aspect_den;
    int average_rate_num;
    int average_rate_den;
    int base_rate_num;
    int base_rate_den;
    int has_rotation;
    double rotation;
    int64_t frames;
    int has_audio;
    char audio_codec[32];
    int audio_rate;
    int audio_channels;
    /* Bits per second as the container states or the demuxer measures it; 0
     * when unknown. */
    int64_t audio_bit_rate;
    /* Microseconds; -1 when unknown. */
    int64_t audio_duration;
} UsvProbe;

_Static_assert(sizeof(((UsvProbe *)0)->format_name) == 128, "UsvProbe.format_name length mismatch");
_Static_assert(sizeof(((UsvProbe *)0)->video_codec) == 32, "UsvProbe.video_codec length mismatch");
_Static_assert(sizeof(((UsvProbe *)0)->pixel_format) == 32, "UsvProbe.pixel_format length mismatch");
_Static_assert(sizeof(((UsvProbe *)0)->audio_codec) == 32, "UsvProbe.audio_codec length mismatch");
#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(UsvProbe) == 312, "UsvProbe size must match Rust RawProbe");
_Static_assert(_Alignof(UsvProbe) == 8, "UsvProbe align must match Rust RawProbe");
_Static_assert(offsetof(UsvProbe, format_name) == 0, "UsvProbe.format_name offset mismatch");
_Static_assert(offsetof(UsvProbe, has_video) == 128, "UsvProbe.has_video offset mismatch");
_Static_assert(offsetof(UsvProbe, video_codec) == 132, "UsvProbe.video_codec offset mismatch");
_Static_assert(offsetof(UsvProbe, pixel_format) == 164, "UsvProbe.pixel_format offset mismatch");
_Static_assert(offsetof(UsvProbe, width) == 196, "UsvProbe.width offset mismatch");
_Static_assert(offsetof(UsvProbe, height) == 200, "UsvProbe.height offset mismatch");
_Static_assert(offsetof(UsvProbe, sample_aspect_num) == 204, "UsvProbe.sample_aspect_num offset mismatch");
_Static_assert(offsetof(UsvProbe, sample_aspect_den) == 208, "UsvProbe.sample_aspect_den offset mismatch");
_Static_assert(offsetof(UsvProbe, average_rate_num) == 212, "UsvProbe.average_rate_num offset mismatch");
_Static_assert(offsetof(UsvProbe, average_rate_den) == 216, "UsvProbe.average_rate_den offset mismatch");
_Static_assert(offsetof(UsvProbe, base_rate_num) == 220, "UsvProbe.base_rate_num offset mismatch");
_Static_assert(offsetof(UsvProbe, base_rate_den) == 224, "UsvProbe.base_rate_den offset mismatch");
_Static_assert(offsetof(UsvProbe, has_rotation) == 228, "UsvProbe.has_rotation offset mismatch");
_Static_assert(offsetof(UsvProbe, rotation) == 232, "UsvProbe.rotation offset mismatch");
_Static_assert(offsetof(UsvProbe, frames) == 240, "UsvProbe.frames offset mismatch");
_Static_assert(offsetof(UsvProbe, has_audio) == 248, "UsvProbe.has_audio offset mismatch");
_Static_assert(offsetof(UsvProbe, audio_codec) == 252, "UsvProbe.audio_codec offset mismatch");
_Static_assert(offsetof(UsvProbe, audio_rate) == 284, "UsvProbe.audio_rate offset mismatch");
_Static_assert(offsetof(UsvProbe, audio_channels) == 288, "UsvProbe.audio_channels offset mismatch");
_Static_assert(offsetof(UsvProbe, audio_bit_rate) == 296, "UsvProbe.audio_bit_rate offset mismatch");
_Static_assert(offsetof(UsvProbe, audio_duration) == 304, "UsvProbe.audio_duration offset mismatch");
#endif

/* Copies `text` into `target` of `capacity` bytes, truncated and terminated. */
static void copy_name(char *target, size_t capacity, const char *text) {
    snprintf(target, capacity, "%s", text ? text : "");
}

/* Probes `data` through the demuxers `formats` names, within `timeout_ms`.
 *
 * The video stream is the first one that is not cover art
 * (`first_video_stream`). Its frame count is the number of its packets a
 * decoder outputs: packets an edit list marks discard are not counted. Its
 * rotation is its display matrix's, counterclockwise in degrees: the matrix
 * the decoder attaches to every frame and the reference-video decoder applies.
 * Nothing is decoded. */
int usv_probe_media(const uint8_t *data, size_t size, const char *formats,
                    int64_t timeout_ms, UsvProbe *probe) {
    memset(probe, 0, sizeof(*probe));
    MemoryReader reader;
    AVFormatContext *input = NULL;
    int code = open_input_memory(data, size, &input, &reader, formats,
                                 deadline_after(timeout_ms));
    if (code != USV_OK) {
        return code;
    }
    copy_name(probe->format_name, sizeof(probe->format_name), input->iformat->name);

    int video = first_video_stream(input);
    int audio = first_stream_of_type(input, AVMEDIA_TYPE_AUDIO);
    if (audio >= 0) {
        AVCodecParameters *parameters = input->streams[audio]->codecpar;
        AVStream *stream = input->streams[audio];
        probe->has_audio = 1;
        copy_name(probe->audio_codec, sizeof(probe->audio_codec),
                  avcodec_get_name(parameters->codec_id));
        probe->audio_rate = parameters->sample_rate;
        probe->audio_channels = parameters->ch_layout.nb_channels;
        probe->audio_bit_rate = parameters->bit_rate;
        probe->audio_duration = stream->duration == AV_NOPTS_VALUE
                                    ? -1
                                    : av_rescale_q(stream->duration, stream->time_base,
                                                   AV_TIME_BASE_Q);
    }
    if (video >= 0) {
        AVStream *stream = input->streams[video];
        AVCodecParameters *parameters = stream->codecpar;
        probe->has_video = 1;
        copy_name(probe->video_codec, sizeof(probe->video_codec),
                  avcodec_get_name(parameters->codec_id));
        copy_name(probe->pixel_format, sizeof(probe->pixel_format),
                  av_get_pix_fmt_name((enum AVPixelFormat)parameters->format));
        probe->width = parameters->width;
        probe->height = parameters->height;
        AVRational aspect = av_guess_sample_aspect_ratio(input, stream, NULL);
        probe->sample_aspect_num = aspect.num;
        probe->sample_aspect_den = aspect.den;
        probe->average_rate_num = stream->avg_frame_rate.num;
        probe->average_rate_den = stream->avg_frame_rate.den;
        probe->base_rate_num = stream->r_frame_rate.num;
        probe->base_rate_den = stream->r_frame_rate.den;
        const AVPacketSideData *matrix = av_packet_side_data_get(
            parameters->coded_side_data, parameters->nb_coded_side_data,
            AV_PKT_DATA_DISPLAYMATRIX);
        if (matrix && matrix->size >= 9 * sizeof(int32_t)) {
            probe->has_rotation = 1;
            probe->rotation = av_display_rotation_get((const int32_t *)matrix->data);
        }

        AVPacket *packet = av_packet_alloc();
        if (!packet) {
            close_input(&input);
            return fail("out of memory allocating a demuxer packet");
        }
        for (;;) {
            if (past(&reader.deadline)) {
                av_packet_free(&packet);
                close_input(&input);
                return fail_deadline("counting the media's packets");
            }
            int status = av_read_frame(input, packet);
            if (status == AVERROR_EOF) {
                break;
            }
            if (status < 0) {
                av_packet_free(&packet);
                close_input(&input);
                return fail_averror("reading the media's packets", status);
            }
            if (packet->stream_index == video && !(packet->flags & AV_PKT_FLAG_DISCARD)) {
                probe->frames++;
            }
            av_packet_unref(packet);
        }
        av_packet_free(&packet);
    }
    close_input(&input);
    return USV_OK;
}

/* ---- reference video decoding -------------------------------------------- */

/* A reference video's decode: the demuxer and decoder of its first video
 * stream that is not cover art, and the filter graph that turns the decoded
 * frames into the clip's RGB24 frames.
 *
 * The decode follows FFmpeg's command-line tool reading the file into
 * `-vf fps=R,trim=start_frame=S,scale=W:H:flags=lanczos,setsar=1` with
 * `-pix_fmt rgb24`, the specification of a reference video's frames:
 *
 * - Timestamps start at the file: the container's start time is subtracted
 *   from every packet, and a format without timestamps has its frames dated
 *   by their durations from zero.
 * - A frame's timestamp is its best-effort timestamp; the end of the stream,
 *   where `fps` stops, is the last frame's timestamp plus its estimated
 *   duration (`frame_duration`).
 * - The graph is configured from the first decoded frame (its pixel format,
 *   size, sample aspect, color space and range), and a display matrix on that
 *   frame puts it upright first (`append_rotation`).
 *
 * Each output frame goes straight into the caller's buffer, and the decode
 * stops once the clip's frames are there. */
typedef struct {
    AVFormatContext *input;
    FileReader file;
    AVCodecContext *decoder;
    AVFilterGraph *graph;
    AVFilterContext *source;
    AVFilterContext *sink;
    AVPacket *packet;
    AVFrame *frame;
    AVFrame *filtered;
    int stream;
    /* Whether the format carries no timestamps (AVFMT_NOTIMESTAMPS). */
    int timestamps_unreliable;
    /* Added to every packet timestamp: the container's start time, negated,
     * in the stream's time base. */
    int64_t offset;
    /* The decoded frame properties the graph was configured with. */
    int width;
    int height;
    int format;
    int color_space;
    int color_range;
    /* The previous frame's timestamp and estimated duration, in the stream's
     * time base; the timestamp is AV_NOPTS_VALUE before the first frame. */
    int64_t last_pts;
    int64_t last_duration;
    /* The clip. */
    int frame_rate;
    int start_frame;
    int frames;
    int clip_width;
    int clip_height;
    uint8_t *rgb24;
    /* Clip frames written so far. */
    int decoded;
} VideoReader;

static void video_reader_free(VideoReader *reader) {
    avfilter_graph_free(&reader->graph);
    av_frame_free(&reader->filtered);
    av_frame_free(&reader->frame);
    av_packet_free(&reader->packet);
    avcodec_free_context(&reader->decoder);
    close_input(&reader->input);
}

/* Appends to `chain` the filters that put a frame upright by its display
 * matrix, each followed by a comma, as FFmpeg's command-line tool inserts
 * them before a stream's filters (autorotation in `fftools/ffmpeg_filter.c`,
 * the angle rounded as `get_rotation` in `fftools/cmdutils.c` rounds it): a
 * transpose for a quarter turn, flips for a half turn or a mirrored matrix,
 * and a free rotation for any other whole angle. */
static void append_rotation(AVBPrint *chain, const int32_t *matrix) {
    /* The clockwise angle in whole degrees, brought into [0, 360). */
    double theta = -round(av_display_rotation_get(matrix));
    theta -= 360 * floor(theta / 360 + 0.9 / 360);

    if (fabs(theta - 90) < 1.0) {
        av_bprintf(chain, "transpose=%s,", matrix[3] > 0 ? "cclock_flip" : "clock");
    } else if (fabs(theta - 180) < 1.0) {
        if (matrix[0] < 0) {
            av_bprintf(chain, "hflip,");
        }
        if (matrix[4] < 0) {
            av_bprintf(chain, "vflip,");
        }
    } else if (fabs(theta - 270) < 1.0) {
        av_bprintf(chain, "transpose=%s,", matrix[3] < 0 ? "clock_flip" : "cclock");
    } else if (fabs(theta) > 1.0) {
        av_bprintf(chain, "rotate=%f*PI/180,", theta);
    } else if (fabs(theta) < 1.0 && matrix[4] < 0) {
        av_bprintf(chain, "vflip,");
    }
}

/* Configures the reader's graph for frames like `frame`. */
static int video_reader_open_graph(VideoReader *reader, const AVFrame *frame) {
    reader->graph = avfilter_graph_alloc();
    if (!reader->graph) {
        return fail("out of memory allocating a filter graph");
    }
    reader->source = avfilter_graph_alloc_filter(reader->graph,
                                                 avfilter_get_by_name("buffer"), "in");
    reader->sink = avfilter_graph_alloc_filter(reader->graph,
                                               avfilter_get_by_name("buffersink"), "out");
    AVBufferSrcParameters *parameters = av_buffersrc_parameters_alloc();
    if (!reader->source || !reader->sink || !parameters) {
        av_free(parameters);
        return fail("out of memory allocating a filter graph's ends");
    }
    parameters->format = frame->format;
    parameters->width = frame->width;
    parameters->height = frame->height;
    parameters->sample_aspect_ratio = frame->sample_aspect_ratio.den > 0
                                          ? frame->sample_aspect_ratio
                                          : (AVRational){0, 1};
    parameters->time_base = reader->input->streams[reader->stream]->time_base;
    parameters->color_space = frame->colorspace;
    parameters->color_range = frame->color_range;
    parameters->alpha_mode = frame->alpha_mode;
    int code = av_buffersrc_parameters_set(reader->source, parameters);
    av_free(parameters);
    if (code < 0) {
        return fail_averror("describing a reference video's frames", code);
    }
    code = avfilter_init_dict(reader->source, NULL);
    if (code >= 0) {
        code = avfilter_init_dict(reader->sink, NULL);
    }
    if (code < 0) {
        return fail_averror("opening a filter graph's ends", code);
    }

    AVBPrint chain;
    av_bprint_init(&chain, 0, AV_BPRINT_SIZE_UNLIMITED);
    const AVFrameSideData *matrix = av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX);
    if (matrix && matrix->size >= 9 * sizeof(int32_t)) {
        append_rotation(&chain, (const int32_t *)matrix->data);
    }
    av_bprintf(&chain,
               "fps=%d,trim=start_frame=%d,scale=%d:%d:flags=lanczos,setsar=1,"
               "format=pix_fmts=rgb24",
               reader->frame_rate, reader->start_frame, reader->clip_width,
               reader->clip_height);
    if (!av_bprint_is_complete(&chain)) {
        av_bprint_finalize(&chain, NULL);
        return fail("out of memory describing a reference video's filters");
    }

    AVFilterInOut *outputs = avfilter_inout_alloc();
    AVFilterInOut *inputs = avfilter_inout_alloc();
    if (!outputs || !inputs) {
        avfilter_inout_free(&outputs);
        avfilter_inout_free(&inputs);
        av_bprint_finalize(&chain, NULL);
        return fail("out of memory linking a filter graph");
    }
    outputs->name = av_strdup("in");
    outputs->filter_ctx = reader->source;
    outputs->pad_idx = 0;
    outputs->next = NULL;
    inputs->name = av_strdup("out");
    inputs->filter_ctx = reader->sink;
    inputs->pad_idx = 0;
    inputs->next = NULL;
    if (!outputs->name || !inputs->name) {
        avfilter_inout_free(&outputs);
        avfilter_inout_free(&inputs);
        av_bprint_finalize(&chain, NULL);
        return fail("out of memory naming filter graph pads");
    }
    code = avfilter_graph_parse_ptr(reader->graph, chain.str, &inputs, &outputs, NULL);
    avfilter_inout_free(&outputs);
    avfilter_inout_free(&inputs);
    av_bprint_finalize(&chain, NULL);
    if (code < 0) {
        return fail_averror("building a reference video's filters", code);
    }
    code = avfilter_graph_config(reader->graph, NULL);
    if (code < 0) {
        return fail_averror("configuring a reference video's filters", code);
    }

    reader->width = frame->width;
    reader->height = frame->height;
    reader->format = frame->format;
    reader->color_space = frame->colorspace;
    reader->color_range = frame->color_range;
    return USV_OK;
}

/* Copies every frame the graph holds into the clip, until the clip is full. */
static int video_reader_drain(VideoReader *reader) {
    size_t row_bytes = (size_t)reader->clip_width * 3;
    size_t frame_bytes = row_bytes * (size_t)reader->clip_height;
    while (reader->decoded < reader->frames) {
        if (past(&reader->file.deadline)) {
            return fail_deadline("filtering a reference video");
        }
        int code = av_buffersink_get_frame(reader->sink, reader->filtered);
        if (code == AVERROR(EAGAIN) || code == AVERROR_EOF) {
            return USV_OK;
        }
        if (code < 0) {
            return fail_averror("filtering a reference video's frame", code);
        }
        AVFrame *out = reader->filtered;
        if (out->format != AV_PIX_FMT_RGB24 || out->width != reader->clip_width ||
            out->height != reader->clip_height) {
            av_frame_unref(out);
            return fail("a reference video's filters produced a frame other than the clip's");
        }
        uint8_t *target = reader->rgb24 + (size_t)reader->decoded * frame_bytes;
        for (int row = 0; row < out->height; row++) {
            memcpy(target + (size_t)row * row_bytes,
                   out->data[0] + (ptrdiff_t)row * out->linesize[0], row_bytes);
        }
        av_frame_unref(out);
        reader->decoded++;
    }
    return USV_OK;
}

/* The duration of the decoded `frame`, in the stream's time base, as FFmpeg's
 * command-line tool estimates it (`video_duration_estimate` in
 * `fftools/ffmpeg_dec.c`): the container's duration when it is reliable, else
 * the distance from the previous frame, else the codec's frame period, else
 * the stream's average frame period, else the previous estimate. */
static int64_t frame_duration(const VideoReader *reader, const AVFrame *frame) {
    const int64_t ts_diff = (frame->pts != AV_NOPTS_VALUE && reader->last_pts != AV_NOPTS_VALUE)
                                ? frame->pts - reader->last_pts
                                : -1;
    /* A container states a duration of 1 when it knows none. */
    const int duration_unreliable = frame->duration == 1 && ts_diff > 2 * frame->duration;
    if (frame->duration > 0 && !reader->timestamps_unreliable && !duration_unreliable) {
        return frame->duration;
    }

    const AVStream *stream = reader->input->streams[reader->stream];
    int64_t codec_duration = 0;
    if (reader->decoder->framerate.num && reader->decoder->framerate.den) {
        AVRational field_rate = av_mul_q(reader->decoder->framerate, (AVRational){2, 1});
        codec_duration = av_rescale_q(frame->repeat_pict + 2, av_inv_q(field_rate),
                                      stream->time_base);
    }
    if (codec_duration > 0 && reader->timestamps_unreliable) {
        return codec_duration;
    }
    if (ts_diff > 0) {
        return ts_diff;
    }
    if (frame->duration > 0) {
        return frame->duration;
    }
    if (codec_duration > 0) {
        return codec_duration;
    }
    if (stream->avg_frame_rate.num && stream->avg_frame_rate.den) {
        int64_t period = av_rescale_q(1, av_inv_q(stream->avg_frame_rate), stream->time_base);
        if (period > 0) {
            return period;
        }
    }
    return reader->last_duration > 1 ? reader->last_duration : 1;
}

/* Dates the decoded frame, hands it to the graph (configured from the first
 * frame) and collects what the graph produced. */
static int video_reader_push(VideoReader *reader) {
    AVFrame *frame = reader->frame;
    frame->pts = frame->best_effort_timestamp;
    if (frame->pts == AV_NOPTS_VALUE) {
        if (reader->last_pts == AV_NOPTS_VALUE) {
            frame->pts = 0;
        } else if (!checked_add_i64(reader->last_pts, reader->last_duration, &frame->pts)) {
            av_frame_unref(frame);
            return fail_invalid("a reference video's frame timestamp overflows");
        }
    }
    reader->last_duration = frame_duration(reader, frame);
    reader->last_pts = frame->pts;

    if (!reader->graph) {
        int code = video_reader_open_graph(reader, frame);
        if (code != USV_OK) {
            av_frame_unref(frame);
            return code;
        }
    } else if (frame->width != reader->width || frame->height != reader->height ||
               frame->format != reader->format || (int)frame->colorspace != reader->color_space ||
               (int)frame->color_range != reader->color_range) {
        av_frame_unref(frame);
        return fail_invalid("a reference video changes its frame size or format mid-stream");
    }
    int code = av_buffersrc_add_frame_flags(reader->source, frame, AV_BUFFERSRC_FLAG_PUSH);
    av_frame_unref(frame);
    if (code < 0) {
        return fail_averror("filtering a reference video's frame", code);
    }
    return video_reader_drain(reader);
}

/* Decodes `packet` (NULL to flush the decoder) and pushes every frame the
 * decoder returns, until the clip is full. */
static int video_reader_decode(VideoReader *reader, AVPacket *packet) {
    for (;;) {
        if (past(&reader->file.deadline)) {
            return fail_deadline("decoding a reference video");
        }
        int sent = avcodec_send_packet(reader->decoder, packet);
        if (sent < 0 && sent != AVERROR(EAGAIN) && sent != AVERROR_EOF) {
            return fail_averror("decoding a reference video's packet", sent);
        }
        for (;;) {
            if (past(&reader->file.deadline)) {
                return fail_deadline("decoding a reference video");
            }
            int code = avcodec_receive_frame(reader->decoder, reader->frame);
            if (code == AVERROR(EAGAIN) || code == AVERROR_EOF) {
                break;
            }
            if (code < 0) {
                return fail_averror("receiving a reference video's frame", code);
            }
            code = video_reader_push(reader);
            if (code != USV_OK) {
                return code;
            }
            if (reader->decoded == reader->frames) {
                return USV_OK;
            }
        }
        /* A decoder whose output was full refuses the packet; with the output
         * drained it takes it now. */
        if (sent != AVERROR(EAGAIN)) {
            return USV_OK;
        }
    }
}

/* Returns nonzero when `name` exactly matches an entry in comma-separated `allowed`. */
static int name_in_csv(const char *name, const char *allowed) {
    if (!name || !allowed) {
        return 0;
    }
    size_t len = strlen(name);
    const char *cursor = allowed;
    while (*cursor != '\0') {
        const char *comma = strchr(cursor, ',');
        size_t item_len = comma ? (size_t)(comma - cursor) : strlen(cursor);
        if (item_len == len && memcmp(cursor, name, len) == 0) {
            return 1;
        }
        if (!comma) {
            break;
        }
        cursor = comma + 1;
    }
    return 0;
}

/* Decodes the clip of the reference video the descriptor `fd` reads, through
 * the demuxers `formats` names and the video codecs `video_codecs` allows,
 * into `rgb24`: `frames` RGB24 frames of `width` x `height`, frame-major, of
 * the video resampled to `frame_rate` frames per second with its first
 * `start_frame` resampled frames skipped, within `timeout_ms`. `size` is the
 * buffer's length and must hold exactly the clip. `decoded` receives the clip
 * frames the video produced, fewer than `frames` when it ends first. The
 * descriptor's offset is not moved. */
int usv_decode_video(int fd, const char *formats, const char *video_codecs, int frame_rate,
                     int start_frame, int frames, int width, int height, int decoder_threads,
                     int64_t timeout_ms, uint8_t *rgb24, size_t size, int *decoded) {
    *decoded = 0;
    if (frame_rate <= 0 || start_frame < 0 || frames <= 0 || width <= 0 || height <= 0) {
        return fail_invalid("a reference video's clip needs a positive rate, extent and frames");
    }
    if (decoder_threads < 1) {
        decoder_threads = 1;
    }
    if (size / 3 / (size_t)width / (size_t)height != (size_t)frames ||
        size != (size_t)frames * (size_t)width * (size_t)height * 3) {
        return fail_invalid("a reference video's rows disagree with its clip");
    }

    VideoReader reader;
    memset(&reader, 0, sizeof(reader));
    reader.frame_rate = frame_rate;
    reader.start_frame = start_frame;
    reader.frames = frames;
    reader.clip_width = width;
    reader.clip_height = height;
    reader.rgb24 = rgb24;
    reader.last_pts = AV_NOPTS_VALUE;

    int code = open_input_file(fd, &reader.input, &reader.file, formats, deadline_after(timeout_ms));
    if (code != USV_OK) {
        return code;
    }
    reader.stream = first_video_stream(reader.input);
    if (reader.stream < 0) {
        video_reader_free(&reader);
        return fail_invalid("a reference video has no video stream");
    }
    AVStream *stream = reader.input->streams[reader.stream];
    const char *codec_name = avcodec_get_name(stream->codecpar->codec_id);
    if (video_codecs && !name_in_csv(codec_name, video_codecs)) {
        video_reader_free(&reader);
        return fail_invalid("a reference video's codec %s is not supported; supported codecs are %s",
                            codec_name, video_codecs);
    }
    const AVCodec *codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (!codec) {
        video_reader_free(&reader);
        return fail_invalid("a reference video's codec %s has no decoder", codec_name);
    }
    reader.decoder = avcodec_alloc_context3(codec);
    reader.packet = av_packet_alloc();
    reader.frame = av_frame_alloc();
    reader.filtered = av_frame_alloc();
    if (!reader.decoder || !reader.packet || !reader.frame || !reader.filtered) {
        video_reader_free(&reader);
        return fail("out of memory allocating a reference video's decoder");
    }
    code = avcodec_parameters_to_context(reader.decoder, stream->codecpar);
    if (code < 0) {
        video_reader_free(&reader);
        return fail_averror("reading a reference video's stream parameters", code);
    }
    reader.decoder->pkt_timebase = stream->time_base;
    /* Honor the supervisor's configured thread budget (`ChildLimits::decoder_threads`) rather
     * than FFmpeg's unbounded `thread_count = 0` auto-detection. */
    reader.decoder->thread_count = decoder_threads;
    code = avcodec_open2(reader.decoder, codec, NULL);
    if (code < 0) {
        video_reader_free(&reader);
        return fail_averror("opening a reference video's decoder", code);
    }
    reader.timestamps_unreliable = (reader.input->iformat->flags & AVFMT_NOTIMESTAMPS) != 0;
    reader.offset = reader.input->start_time == AV_NOPTS_VALUE
                        ? 0
                        : av_rescale_q(-reader.input->start_time, AV_TIME_BASE_Q,
                                       stream->time_base);

    while (reader.decoded < reader.frames) {
        if (past(&reader.file.deadline)) {
            video_reader_free(&reader);
            return fail_deadline("decoding a reference video");
        }
        int status = av_read_frame(reader.input, reader.packet);
        if (status == AVERROR_EOF) {
            break;
        }
        if (status < 0) {
            video_reader_free(&reader);
            return fail_averror("reading a reference video", status);
        }
        if (reader.packet->stream_index != reader.stream || reader.packet->size == 0) {
            av_packet_unref(reader.packet);
            continue;
        }
        if (reader.timestamps_unreliable) {
            reader.packet->pts = AV_NOPTS_VALUE;
            reader.packet->dts = AV_NOPTS_VALUE;
        } else {
            if (reader.packet->pts != AV_NOPTS_VALUE &&
                !checked_add_i64(reader.packet->pts, reader.offset, &reader.packet->pts)) {
                av_packet_unref(reader.packet);
                video_reader_free(&reader);
                return fail_invalid("a reference video's packet pts overflows");
            }
            if (reader.packet->dts != AV_NOPTS_VALUE &&
                !checked_add_i64(reader.packet->dts, reader.offset, &reader.packet->dts)) {
                av_packet_unref(reader.packet);
                video_reader_free(&reader);
                return fail_invalid("a reference video's packet dts overflows");
            }
        }
        code = video_reader_decode(&reader, reader.packet);
        av_packet_unref(reader.packet);
        if (code != USV_OK) {
            video_reader_free(&reader);
            return code;
        }
    }

    if (reader.decoded < reader.frames) {
        code = video_reader_decode(&reader, NULL);
        if (code == USV_OK && reader.graph && reader.decoded < reader.frames) {
            /* The stream ends one estimated duration after its last frame,
             * which is where `fps` emits its last frames. */
            int64_t end_pts = 0;
            if (reader.last_pts == AV_NOPTS_VALUE) {
                end_pts = 0;
            } else if (!checked_add_i64(reader.last_pts, reader.last_duration, &end_pts)) {
                video_reader_free(&reader);
                return fail_invalid("a reference video's end timestamp overflows");
            }
            int closed = av_buffersrc_close(reader.source, end_pts,
                                            AV_BUFFERSRC_FLAG_PUSH);
            code = closed < 0 ? fail_averror("ending a reference video's filters", closed)
                              : video_reader_drain(&reader);
        }
        if (code != USV_OK) {
            video_reader_free(&reader);
            return code;
        }
    }
    *decoded = reader.decoded;
    video_reader_free(&reader);
    return USV_OK;
}
