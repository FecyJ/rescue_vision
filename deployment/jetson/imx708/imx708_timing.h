/* SPDX-License-Identifier: GPL-2.0 */
/* Register-domain arithmetic shared with the host-side numerical tests. */
#ifndef RESCUE_IMX708_TIMING_H
#define RESCUE_IMX708_TIMING_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdint.h>
typedef uint64_t u64;
typedef uint32_t u32;
#endif

/* VT PLL clocks for mode-table order: full resolution, then 2x2 binning.
 * These drive register timing, independently of the 450 MHz CSI link PLL.
 */
static inline u64 imx708_vt_pixel_clock(unsigned int mode)
{
    return mode == 0 ? 595200000ULL : 585600000ULL;
}

static inline u32 imx708_gain_code(u64 gain, u32 factor)
{
    u64 code;
    if (gain < factor)
        gain = factor;
    code = 1024 - (1024ULL * factor / gain);
    return code > 978 ? 978 : code;
}

static inline u32 imx708_frame_lines(u64 clock, u32 line_length,
                                    u64 rate, u32 factor, u32 minimum)
{
    u64 lines = clock * factor / line_length / rate;
    if (lines < minimum)
        lines = minimum;
    return lines > 65535 ? 65535 : lines;
}

static inline u32 imx708_exposure_lines(u64 exposure, u64 clock,
        u32 line_length, u32 factor, u32 frame_length, u32 minimum, u32 step)
{
    u64 lines = exposure * clock / factor / line_length;
    u32 maximum = frame_length - 48;
    if (lines < minimum)
        lines = minimum;
    if (lines > maximum)
        lines = maximum;
    return lines / step * step;
}
#endif
