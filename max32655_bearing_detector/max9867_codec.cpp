#include "max9867_codec.h"

#include <stddef.h>
#include <stdint.h>
#include "i2c.h"
#include "mxc_device.h"
#include "mxc_errors.h"

#define MAX9867_I2C_FREQ       400000
#define MAX9867_ADDR           0x18
#define MAX9867_REVID          0x42

// Register addresses
#define MAX9867_00_STATUS      0x00
#define MAX9867_04_INT_EN      0x04
#define MAX9867_05_SYS_CLK     0x05
#define MAX9867_06_CLK_HIGH    0x06
#define MAX9867_07_CLK_LOW     0x07
#define MAX9867_08_DAI_FORMAT  0x08
#define MAX9867_09_DAI_CLOCK   0x09
#define MAX9867_0A_DIG_FILTER  0x0A
#define MAX9867_0D_LVL_ADC     0x0D
#define MAX9867_0E_LVL_LI_L    0x0E
#define MAX9867_0F_LVL_LI_R    0x0F
#define MAX9867_10_VOL_L       0x10
#define MAX9867_11_VOL_R       0x11
#define MAX9867_15_MIC         0x15
#define MAX9867_16_MODE        0x16
#define MAX9867_17_PWR_SYS     0x17
#define MAX9867_FF_REV_ID      0xFF

#define MAX9867_PSCLK_POS      4
#define MAX9867_NI_UPPER_48KHZ 0x60
#define MAX9867_NI_LOWER_48KHZ 0x00

#define MAX9867_MAS            (1 << 7)
#define MAX9867_DLY            (1 << 4)
#define MAX9867_HIZOFF         (1 << 3)
#define MAX9867_BSEL_PCLK_DIV8 0x06

#define MAX9867_AVL_POS        4
#define MAX9867_AVR_POS        0
#define MAX9867_LI_MUTE        (1 << 6)
#define MAX9867_DIGMICR_POS    4
#define MAX9867_STEREO_SE_CLK  4

#define MAX9867_SHDN           (1 << 7)
#define MAX9867_DALEN          (1 << 3)
#define MAX9867_DAREN          (1 << 2)
#define MAX9867_ADLEN          (1 << 1)
#define MAX9867_ADREN          (1 << 0)

#define MHZ(N)                 ((N) * 1000000)

static mxc_i2c_req_t s_i2c_req;

static int reg_write(uint8_t reg, uint8_t val)
{
    uint8_t buf[2] = { reg, val };
    s_i2c_req.tx_buf = buf;
    s_i2c_req.tx_len = sizeof(buf);
    s_i2c_req.rx_len = 0;
    return MXC_I2C_MasterTransaction(&s_i2c_req);
}

static int reg_read(uint8_t reg, uint8_t *dest)
{
    uint8_t buf[1] = { reg };
    s_i2c_req.tx_buf = buf;
    s_i2c_req.tx_len = sizeof(buf);
    s_i2c_req.rx_buf = dest;
    s_i2c_req.rx_len = 1;
    return MXC_I2C_MasterTransaction(&s_i2c_req);
}

int max9867_codec_status(void)
{
    uint8_t status = 0;
    int err = reg_read(MAX9867_00_STATUS, &status);
    return (err != E_NO_ERROR) ? err : (int)status;
}

int max9867_codec_init(mxc_i2c_regs_t *i2c_inst, int mclk_hz, int sample_rate_hz)
{
    (void)sample_rate_hz; // Configured for 48 kHz (NI = 0x6000 @ 12.288 MHz MCLK)
    int err;
    uint8_t rev_id = 0;
    int psclk;

    if ((err = MXC_I2C_Init(i2c_inst, TRUE, 0)) != E_NO_ERROR) {
        return err;
    }
    MXC_I2C_SetFrequency(i2c_inst, MAX9867_I2C_FREQ);

    s_i2c_req.i2c = i2c_inst;
    s_i2c_req.addr = MAX9867_ADDR;
    s_i2c_req.restart = 0;
    s_i2c_req.callback = NULL;

    if ((err = reg_read(MAX9867_FF_REV_ID, &rev_id)) != E_NO_ERROR) {
        return err;
    }
    if (rev_id != MAX9867_REVID) {
        return E_NOT_SUPPORTED;
    }

    if ((err = reg_write(MAX9867_17_PWR_SYS, 0x00)) != E_NO_ERROR) {
        return err;
    }

    for (int r = MAX9867_04_INT_EN; r < MAX9867_17_PWR_SYS; r++) {
        if ((err = reg_write((uint8_t)r, 0x00)) != E_NO_ERROR) {
            return err;
        }
    }

    if ((mclk_hz < MHZ(10)) || (mclk_hz > MHZ(60))) {
        return E_INVALID;
    } else if (mclk_hz < MHZ(20)) {
        psclk = 0x1;
    } else if (mclk_hz < MHZ(40)) {
        psclk = 0x2;
    } else {
        psclk = 0x3;
    }

    if ((err = reg_write(MAX9867_05_SYS_CLK, (uint8_t)(psclk << MAX9867_PSCLK_POS))) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_06_CLK_HIGH, MAX9867_NI_UPPER_48KHZ)) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_07_CLK_LOW, MAX9867_NI_LOWER_48KHZ)) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_09_DAI_CLOCK, MAX9867_BSEL_PCLK_DIV8)) != E_NO_ERROR) {
        return err;
    }
    // Master I2S format (codec drives BCLK and LRCLK)
    if ((err = reg_write(MAX9867_08_DAI_FORMAT, MAX9867_MAS | MAX9867_DLY | MAX9867_HIZOFF)) != E_NO_ERROR) {
        return err;
    }

    // Digital audio filter + onboard Right digital MEMS microphone
    if ((err = reg_write(MAX9867_0A_DIG_FILTER, 0xA2)) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_15_MIC, (uint8_t)(0x1 << MAX9867_DIGMICR_POS))) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_0D_LVL_ADC, (3 << MAX9867_AVL_POS) | (3 << MAX9867_AVR_POS))) != E_NO_ERROR) {
        return err;
    }

    // Mute line-in
    if ((err = reg_write(MAX9867_0E_LVL_LI_L, 0x0C | MAX9867_LI_MUTE)) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_0F_LVL_LI_R, 0x0C | MAX9867_LI_MUTE)) != E_NO_ERROR) {
        return err;
    }

    // Headphone mode & DAC volume (kept powered per MSDK reference)
    if ((err = reg_write(MAX9867_16_MODE, MAX9867_STEREO_SE_CLK)) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_10_VOL_L, 0x04)) != E_NO_ERROR) {
        return err;
    }
    if ((err = reg_write(MAX9867_11_VOL_R, 0x04)) != E_NO_ERROR) {
        return err;
    }

    // Power up codec + both ADC/digmic paths
    return reg_write(MAX9867_17_PWR_SYS,
                     MAX9867_SHDN | MAX9867_DALEN | MAX9867_DAREN | MAX9867_ADLEN | MAX9867_ADREN);
}

int max9867_codec_shutdown(void)
{
    int err = reg_write(MAX9867_08_DAI_FORMAT, 0);
    if (err != E_NO_ERROR) {
        return err;
    }
    return reg_write(MAX9867_17_PWR_SYS, 0);
}
