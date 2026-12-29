# 땅콩이

말을 걸면 목소리로 대답해 주는 음성 대화 웹페이지입니다. 인형을 누르고 말하면 땅콩이가 듣고 대답합니다. 정해진 주제 없이 아무 이야기나 할 수 있습니다.

## 작동 방식

STT와 TTS를 이용한 방식이며, 세 가지 AI 모델이 모두 내 컴퓨터의 GPU에서 돌아가도록 만들었습니다.

| 순서 | 하는 일 | 사용한 모델 |
|---|---|---|
| 1. 듣기 (STT) | 목소리를 글자로 바꾸기 | openai/whisper-large-v3-turbo |
| 2. 대답 | 대답할 말 만들기 | qwen3.5:4b (Ollama) |
| 3. 읽기 (TTS) | 글자를 목소리로 바꾸기 | facebook/mms-tts-kor |

맥에서는 맥 GPU(Apple M 시리즈), 윈도우에서는 엔비디아 GPU를 자동으로 찾아서 씁니다. GPU가 없으면 CPU로 돌아가서 느립니다.

## TTS 목소리 종류

한국어를 읽을 수 있는 TTS 모델과 목소리를 정리했습니다. 땅콩이는 이 중 MMS-TTS를 씁니다.

| TTS | 목소리 | 돌아가는 곳 |
|---|---|---|
| **MMS-TTS (사용 중)** | 한국어 기본 목소리 1가지 | 내 컴퓨터 |
| MeloTTS | 한국어 목소리 1가지 (KR) | 내 컴퓨터 |
| Qwen3-TTS | 목소리 9가지 (아래 표) | 내 컴퓨터 |
| Microsoft Azure | SunHi(여성), InJoon(남성), Hyunsu(남성), BongJin, GookMin, JiMin, SeoHyeon, SoonBok, YuJin | 인터넷 서버 |

Qwen3-TTS의 목소리 9가지는 모두 한국어를 읽을 수 있고, 원래 한국어 목소리는 Sohee입니다.

| 목소리 | 성별 | 특징 | 원래 언어 |
|---|---|---|---|
| Sohee | 여성 | 따뜻하고 감정이 풍부함 | 한국어 |
| Ono_Anna | 여성 | 가볍고 장난스러움 | 일본어 |
| Vivian | 여성 | 밝고 개성 있음 | 중국어 |
| Serena | 여성 | 따뜻하고 부드러움 | 중국어 |
| Uncle_Fu | 남성 | 낮고 중후함 | 중국어 |
| Dylan | 남성 | 젊고 자연스러움 | 중국어 (베이징) |
| Eric | 남성 | 활기차고 살짝 허스키함 | 중국어 (쓰촨) |
| Ryan | 남성 | 힘 있고 리듬감 있음 | 영어 |
| Aiden | 남성 | 밝고 또렷함 | 영어 |

### 땅콩이의 목소리

`facebook/mms-tts-kor`의 기본 목소리를 1.25배 높여서 귀여운 톤으로 만들고, 말이 빨라지지 않게 속도를 맞췄습니다. 높이는 `server.py`의 `CUTE` 숫자로 바꿀 수 있습니다. 1이면 원래 목소리이고, 숫자가 클수록 높아집니다. 특정 인물의 목소리를 따라 한 것이 아닙니다.

### 출처

- [MMS-TTS](https://huggingface.co/facebook/mms-tts-kor)
- [MeloTTS](https://huggingface.co/myshell-ai/MeloTTS-Korean)
- [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
- [Azure 한국어 목소리 목록](https://json2video.com/ai-voices/azure/languages/korean/)

## 파일

| 파일 | 설명 |
|---|---|
| `voice.html` | 웹페이지 화면과 녹음, 재생 |
| `server.py` | 듣기, 대답, 읽기를 처리하는 서버 |
| `setup.txt` | 윈도우 컴퓨터에서 세팅하는 방법 |

## 실행 방법 (맥)

[Ollama](https://ollama.com)와 파이썬이 필요합니다. 처음에는 AI 모델을 몇 GB 내려받습니다. 윈도우는 `setup.txt`를 보고 따라 하면 됩니다.

```bash
# 대답하는 AI 모델 내려받기
ollama pull qwen3.5:4b
# 파이썬 공간 만들기
python3 -m venv env
# 필요한 도구 설치하기
env/bin/python -m pip install torch transformers uroman numpy
# 땅콩이 켜기
env/bin/python server.py
```

크롬에서 `http://localhost:8765`를 열고 마이크를 허용합니다. 인형을 누르고 말하면, 말을 멈췄을 때 자동으로 대답합니다.

## 링크로 공유하기

Cloudflare의 `cloudflared`를 설치하고, 서버를 켜 둔 채로 새 터미널에서 실행합니다.

```bash
# 인터넷 링크 만들기
cloudflared tunnel --url http://localhost:8765
```

화면에 나오는 `trycloudflare.com` 주소로 다른 사람도 접속할 수 있습니다. 컴퓨터가 켜져 있는 동안만 열리고, 다시 켜면 주소가 바뀝니다.

## 참고

- 읽기 모델(facebook/mms-tts-kor)은 CC-BY-NC 4.0 라이선스라서 비상업용으로만 쓸 수 있습니다.
- 페이지 안의 인형 그림은 이 프로젝트를 위해 새로 그린 것입니다.
