#!/bin/zsh
# Phone-style test clips from validation recordings: 8 s, mono, high-passed with light noise
# (like a phone mic), then encoded the way phones and browsers save audio.
# Usage: make_phone_clips.sh <out dir> <audio file>...
out=$1; shift
mkdir -p $out
for f in "$@"; do
  b=${${f:t}:r}
  pre=(-y -v error -t 8 -i "$f" -f lavfi -t 8 -i "anoisesrc=color=pink:amplitude=0.003:sample_rate=48000"
       -filter_complex "[0:a]aformat=channel_layouts=mono,aresample=48000,highpass=f=120[a];[a][1:a]amix=inputs=2:duration=first,volume=2")
  ffmpeg $pre -c:a aac -b:a 64k "$out/${b}__ios_voice_memo.m4a"          # iPhone Voice Memos / Safari audio/mp4
  ffmpeg $pre -c:a aac -b:a 96k -f caf "$out/${b}__ios_native.caf"        # iOS AVAudioRecorder
  ffmpeg $pre -c:a libopus -b:a 32k "$out/${b}__android_chrome.webm"     # Android Chrome MediaRecorder audio/webm
  ffmpeg $pre -ar 8000 -c:a libopencore_amrnb -b:a 12.2k "$out/${b}__android_amr.3gp" 2>/dev/null \
    || ffmpeg $pre -ar 16000 -c:a aac -b:a 32k "$out/${b}__android_aac.3gp"  # old Android recorders
  ffmpeg $pre -c:a libmp3lame -b:a 96k "$out/${b}__mp3.mp3"
  ffmpeg $pre -c:a libvorbis -q:a 3 "$out/${b}__ogg.ogg"
  ffmpeg $pre -c:a flac "$out/${b}__flac.flac"
  ffmpeg $pre -ar 44100 -ac 2 -c:a pcm_s16le "$out/${b}__wav_stereo44k.wav"
done
