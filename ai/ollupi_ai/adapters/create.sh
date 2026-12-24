#!/bin/bash
set -euo pipefail
cd "$AI_HOME"
DRAWTHINGS_MODELS_DIR="${AI_DRAW_DIR:-$AI_HOME/models}"
kind=${1:-}
prompt=${2:-}
case "$kind" in
  image)
    model=qwen_image_2.1_turbo_i4x.ckpt
    ext=png
    prompt=${prompt:-'一张精致的定格动画电影海报。雨夜深蓝色的小巷，一只红棕色小熊猫穿着姜黄色围裙，在一扇亮着暖灯的木窗后双手捧着一杯茶。门口温暖的奶油色灯箱上有清晰端正的两个黑色中文大字“夜茶”。陶土和毛毡的手工微缩质感，窗玻璃上细密的水珠，湿润路面倒影，冷暖色对比，画面简洁，正方形构图。除灯箱文字之外没有任何文字或标记。'}
    opts=(--width "${WIDTH:-1024}" --height "${HEIGHT:-1024}" --steps 8 --cfg 1 --config-file "$AI_HOME/config/qwen.json")
    ;;
  video)
    model=wan_v2.2_5b_ti2v_q8p.ckpt
    ext=mp4
    default_seed=61824
    prompt=${prompt:-'Wide establishing shot, a tall red and white striped lighthouse stands centered and fully visible on a dark rocky coastline. Powerful teal ocean waves surge and crash into the black rocks in the foreground, throwing white sea spray into the air, white foam curling back into the ocean. Warm golden sunset illuminates the lighthouse and pink clouds. Cinematic nature documentary, photorealistic, distant horizon, locked camera, continuous wave motion.'}
    opts=(--width "${WIDTH:-768}" --height "${HEIGHT:-448}" --frames "${FRAMES:-49}" --steps "${STEPS:-20}" --cfg 5 --config-file "$AI_HOME/config/wan.json" --negative-prompt 'blurry, frozen image, static, out of frame, text, watermark, jump cuts, camera shake')
    ;;
  *) echo "用法  ai image|video [提示词]" >&2; exit 2 ;;
esac
dest="$AI_HOME/outputs/${kind}-$(date +%Y%m%d-%H%M%S)-$$.$ext"
[[ -x bin/draw-things-cli && -s "$DRAWTHINGS_MODELS_DIR/$model" ]] || { echo "本地模型尚未就绪，请查看下载进度。" >&2; exit 1; }
echo "输出文件 $dest"
time bin/draw-things-cli generate --local --offline --no-download-missing --disable-preview --models-dir "$DRAWTHINGS_MODELS_DIR" --model "$model" --prompt "$prompt" --seed "${SEED:-${default_seed:-873156}}" "${opts[@]}" --output "$dest"
test -s "$dest"
echo "已保存 $dest"
