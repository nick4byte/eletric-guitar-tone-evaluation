#include <string.h>
#include <stdlib.h>
#include "pcm_tap.h"

#define RB_SIZE 16384           // 2 的次方，約 1 秒 @16 kHz
static int16_t rb[RB_SIZE];
static volatile uint32_t rb_head = 0;   // 只有 handle() 寫
static volatile uint32_t rb_tail = 0;   // 只有 pcm_tap_read() 寫
static volatile pcm_tap_stats_t st;

static int tap_handle(void *p, void *input, void *output)
{
    mm_queue_item_t *it = (mm_queue_item_t *)input;
    (void)p;
    (void)output;
    if (it == NULL || it->data_addr == 0 || it->size == 0) {
        return 0;
    }
    st.items++;
    st.last_size = it->size;
    st.last_type = it->type;

    const int16_t *s = (const int16_t *)it->data_addr;
    uint32_t n = it->size / 2;
    uint32_t h = rb_head;
    for (uint32_t i = 0; i < n; i++) {
        if (h - rb_tail >= RB_SIZE) {
            st.dropped += n - i;
            break;
        }
        rb[h & (RB_SIZE - 1)] = s[i];
        h++;
    }
    rb_head = h;
    return 0;
}

uint32_t pcm_tap_read(int16_t *dst, uint32_t max)
{
    uint32_t t = rb_tail;
    uint32_t avail = rb_head - t;
    uint32_t n = avail < max ? avail : max;
    for (uint32_t i = 0; i < n; i++) {
        dst[i] = rb[(t + i) & (RB_SIZE - 1)];
    }
    rb_tail = t + n;
    return n;
}

void pcm_tap_get_stats(pcm_tap_stats_t *out)
{
    memcpy(out, (const void *)&st, sizeof(st));
}

static int tap_control(void *p, int cmd, int arg)
{
    (void)p;
    (void)cmd;
    (void)arg;
    return 0;
}

static void *tap_create(void *parent)
{
    (void)parent;
    return malloc(4);   // 不需要 context，但 create 不能回 NULL
}

static void *tap_destroy(void *p)
{
    free(p);
    return NULL;
}

static void *tap_new_item(void *p)
{
    (void)p;
    return NULL;
}

static void *tap_del_item(void *p, void *d)
{
    (void)p;
    (void)d;
    return NULL;
}

mm_module_t pcm_tap_module = {
    .create = tap_create,
    .destroy = tap_destroy,
    .control = tap_control,
    .handle = tap_handle,
    .new_item = tap_new_item,
    .del_item = tap_del_item,
    .output_type = MM_TYPE_NONE,
    .module_type = MM_TYPE_ASINK,
    .name = "pcm_tap"
};
