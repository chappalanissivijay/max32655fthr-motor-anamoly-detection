#ifndef MAX9867_CODEC_H
#define MAX9867_CODEC_H

#include <stdint.h>
#include "i2c_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Enable onboard microphone 1.8V rail via MAX20303 PMIC LDO1 (best-effort)
 * and configure MAX9867 codec on I2C1 for 48 kHz I2S master digital mic capture.
 */
int max9867_codec_init(mxc_i2c_regs_t *i2c_inst, int mclk_hz, int sample_rate_hz);
int max9867_codec_shutdown(void);
int max9867_codec_status(void);

#ifdef __cplusplus
}
#endif

#endif // MAX9867_CODEC_H
