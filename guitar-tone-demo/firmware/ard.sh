#!/bin/bash
# AMB82-mini 的編譯 / 燒錄 / 序列埠，用 arduino-cli，不需要 Arduino IDE。
#
#   ./firmware/ard.sh setup                      第一次：裝板子套件
#   ./firmware/ard.sh build   firmware/m1_i2s_probe
#   ./firmware/ard.sh upload  firmware/m1_i2s_probe
#   ./firmware/ard.sh monitor
#
# 板子版本預設 V2，若板子上印的是 V1，執行前設 BOARD=V1。
# 序列埠自動抓第一個 /dev/cu.usb*，抓錯就自己設 PORT=/dev/cu.xxx。
# 燒錄失敗（ping fail / download fail）時：
#   預設手動按 UART_DOWNLOAD + RESET 進入下載模式；AUTO=1 改用自動模式
#   UPBAUD=230400  降低燒錄速度（可選 2M、1M、230400，預設 1M）
set -e

INDEX_URL="https://github.com/Ameba-AIoT/ameba-arduino-pro2/raw/dev/Arduino_package/package_realtek_amebapro2_early_index.json"
BOARD="${BOARD:-V2}"
AUTO="${AUTO:-0}"   # 這塊板子自動模式會失敗，預設手動
UPBAUD="${UPBAUD:-1M}"
if [ "$AUTO" = "1" ]; then AUTOMODE=Enable; else AUTOMODE=Disable; fi
FQBN="realtek:AmebaPro2:Ameba_AMB82-MINI-${BOARD}:01_AutoUploadMode=${AUTOMODE},02_UploadBaudrate=${UPBAUD}"
BAUD=115200

if ! command -v arduino-cli >/dev/null; then
    echo "找不到 arduino-cli，先執行：brew install arduino-cli"
    exit 1
fi

find_port() {
    if [ -n "$PORT" ]; then echo "$PORT"; return; fi
    local p
    p=$(ls /dev/cu.usb* 2>/dev/null | head -1)
    if [ -z "$p" ]; then
        echo "找不到板子的序列埠，確認 USB 線有接（要能傳資料的線），或手動設 PORT" >&2
        exit 1
    fi
    echo "$p"
}

cmd="$1"; sketch="$2"
case "$cmd" in
    setup)
        arduino-cli config init --overwrite >/dev/null 2>&1 || true
        arduino-cli config add board_manager.additional_urls "$INDEX_URL"
        arduino-cli core update-index
        arduino-cli core install realtek:AmebaPro2
        arduino-cli core list
        ;;
    build)
        arduino-cli compile --fqbn "$FQBN" "$sketch"
        ;;
    upload)
        port=$(find_port)
        echo "port: $port  auto=$AUTOMODE  baud=$UPBAUD"
        if [ "$AUTO" != "1" ]; then
            echo "手動進入下載模式：按住 UART_DOWNLOAD，按一下 RESET，放開兩個鍵，再按 Enter"
            read -r
        fi
        arduino-cli compile --fqbn "$FQBN" --upload -p "$port" "$sketch"
        ;;
    monitor)
        port=$(find_port)
        # DTR/RTS 拉高可能讓板子停在下載模式，所以關掉
        arduino-cli monitor -p "$port" -c baudrate=$BAUD,dtr=off,rts=off
        ;;
    *)
        echo "用法: $0 setup | build <sketch資料夾> | upload <sketch資料夾> | monitor"
        exit 1
        ;;
esac
