#include "stm32f1xx_hal.h"
#include "dms_wire.h"
#include "simulator.h"

/* Dedicated test build: USART1 PA9 TX -> gateway RX, PA10 RX reserved. */
static UART_HandleTypeDef uart;

void SysTick_Handler(void) { HAL_IncTick(); }

static void uart_init(void) {
    __HAL_RCC_AFIO_CLK_ENABLE();
    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_USART1_CLK_ENABLE();
    GPIO_InitTypeDef pins = {0};
    pins.Pin = GPIO_PIN_9;
    pins.Mode = GPIO_MODE_AF_PP;
    pins.Speed = GPIO_SPEED_FREQ_HIGH;
    HAL_GPIO_Init(GPIOA, &pins);
    pins.Pin = GPIO_PIN_10;
    pins.Mode = GPIO_MODE_INPUT;
    pins.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(GPIOA, &pins);
    uart.Instance = USART1;
    uart.Init.BaudRate = 115200;
    uart.Init.WordLength = UART_WORDLENGTH_8B;
    uart.Init.StopBits = UART_STOPBITS_1;
    uart.Init.Parity = UART_PARITY_NONE;
    uart.Init.Mode = UART_MODE_TX_RX;
    uart.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    uart.Init.OverSampling = UART_OVERSAMPLING_16;
    if (HAL_UART_Init(&uart) != HAL_OK) while (1) { }
}

int main(void) {
    HAL_Init(); /* Default reset clock HSI 8 MHz, no external oscillator required. */
    uart_init();
    uint32_t sequence = 0;
    uint32_t last = HAL_GetTick() - 2000u;
    for (;;) {
        uint32_t now = HAL_GetTick();
        if ((uint32_t)(now - last) >= 2000u) {
            last = now;
            ++sequence;
            dms_telemetry_t sample = dms_sim_sample(sequence);
            uint8_t frame[DMS_WIRE_MAX_FRAME];
            size_t length = dms_wire_encode(&sample, frame);
            if (HAL_UART_Transmit(&uart, frame, (uint16_t)length, 100) != HAL_OK) {
                /* Sequence still advances; gateway can report a missing frame. */
            }
        }
        HAL_Delay(1);
    }
}
