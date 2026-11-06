/* SPDX-License-Identifier: GPL-2.0 */
#include <assert.h>
#include "imx708_timing.h"

int main(void)
{
    assert(imx708_gain_code(16, 16) == 0);
    assert(imx708_gain_code(32, 16) == 512);
    assert(imx708_gain_code(256, 16) == 960);
    assert(imx708_gain_code(1000000, 16) == 978);
    /* Using CSI's 180 Mpixel/s here would silently change physical FPS/exposure. */
    assert(imx708_frame_lines(imx708_vt_pixel_clock(1), 7824, 20000000, 1000000, 1336) == 3742);
    assert(imx708_frame_lines(imx708_vt_pixel_clock(0), 15648, 14000000, 1000000, 2650) == 2716);
    assert(imx708_frame_lines(585600000, 7824, 100000000, 1000000, 1336) == 1336);
    assert(imx708_frame_lines(585600000, 7824, 1, 1000000, 1336) == 65535);
    assert(imx708_exposure_lines(2000, imx708_vt_pixel_clock(1), 7824, 1000000, 3742, 4, 2) == 148);
    assert(imx708_exposure_lines(1, 585600000, 7824, 1000000, 3742, 4, 2) == 4);
    assert(imx708_exposure_lines(1000000, 585600000, 7824, 1000000, 3742, 4, 2) == 3694);
    return 0;
}
