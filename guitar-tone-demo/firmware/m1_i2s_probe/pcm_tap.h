// pcm_tap: 接在 StreamIO 輸出端的 MMF sink module，把 PCM 存進 ring buffer 給 loop() 讀。
// 寫法參考官方 POC/src/module_rgbled.c。
#ifndef PCM_TAP_H
#define PCM_TAP_H

#include <stdint.h>
#include "mmf2_module.h"

#ifdef __cplusplus
extern "C" {
#endif

extern mm_module_t pcm_tap_module;

// 讀出最多 max 個樣本，回傳實際讀到的數量（只給單一 consumer 用）
uint32_t pcm_tap_read(int16_t *dst, uint32_t max);

typedef struct {
    uint32_t items;      // 收到幾個 queue item
    uint32_t dropped;    // ring buffer 滿了丟掉的樣本數
    uint32_t last_size;  // 最近一個 item 的 bytes
    uint32_t last_type;  // 最近一個 item 的 type（codec id）
} pcm_tap_stats_t;

void pcm_tap_get_stats(pcm_tap_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif
