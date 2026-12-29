# 이 파일은 웹페이지를 보여주고, 듣기(STT) -> 대답(AI) -> 읽기(TTS)를 GPU로 처리해 줘요
import io  # 소리 파일을 메모리에서 만드는 도구
import json  # 데이터를 주고받는 형식을 다루는 도구
import os  # 파일 위치를 찾는 도구
import threading  # 여러 사람이 써도 차례를 지키게 하는 도구
import urllib.error  # 연결 오류를 다루는 도구
import urllib.request  # AI에게 요청을 보내는 도구
import wave  # 소리 파일(wav)을 만드는 도구
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # 웹 서버를 만드는 도구

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # 맥 GPU가 못 하는 계산만 CPU에 맡기기
import numpy as np  # 소리를 숫자로 다루는 도구
import torch  # GPU로 계산하는 도구
from transformers import AutoTokenizer, VitsModel, pipeline  # AI 모델을 불러오는 도구

MODEL = "qwen3.5:4b"  # 사용할 AI 이름
OLLAMA = "http://127.0.0.1:11434/api/chat"  # 이 컴퓨터에서 도는 AI의 주소
PORT = 8765  # 웹페이지 번호
CUTE = 1.25  # 목소리의 귀여움 (숫자가 클수록 높고 귀여운 목소리, 1이면 원래 목소리)
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice.html")  # 보여줄 웹페이지 파일 위치
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # AI에게 바로 연결하는 통로


GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"  # 엔비디아 GPU, 맥 GPU 순서로 찾기
NAMES = {"cuda": "엔비디아 GPU", "mps": "맥 GPU", "cpu": "CPU (GPU를 못 찾았어요!)"}  # 화면에 보여줄 이름
lock = threading.Lock()  # GPU를 한 번에 한 명씩 쓰게 하는 자물쇠

print("듣기(STT) 모델을 불러오는 중이에요. 처음에는 내려받느라 오래 걸려요")  # 안내하기
stt = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=GPU, dtype=torch.float32 if GPU == "cpu" else torch.float16)  # 목소리를 글자로 바꾸는 모델
print("읽기(TTS) 모델을 불러오는 중이에요")  # 안내하기
tts_words = AutoTokenizer.from_pretrained("facebook/mms-tts-kor")  # 글자를 모델이 아는 형태로 바꾸는 도구
tts = VitsModel.from_pretrained("facebook/mms-tts-kor").to(GPU)  # 글자를 목소리로 바꾸는 모델
tts.speaking_rate = tts.speaking_rate / CUTE  # 목소리를 높이면 말이 빨라지니까 미리 천천히 말하게 하기


def listen(data):  # 목소리를 글자로 바꾸는 기능 (STT)
    sound = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768  # 받은 소리를 숫자로 바꾸기
    if len(sound) < 4800 or np.abs(sound).max() < 0.01:  # 너무 짧거나 조용하면
        return ""  # 아무 말도 안 한 것으로 하기
    with lock:  # GPU 차례 지키기
        result = stt({"array": sound, "sampling_rate": 16000}, generate_kwargs={"language": "korean", "task": "transcribe"})  # GPU로 한국어 알아듣기
    return result["text"].strip()  # 알아들은 글자 돌려주기


def speak(text):  # 글자를 목소리로 바꾸는 기능 (TTS)
    words = tts_words(text, return_tensors="pt").to(GPU)  # 글자를 준비해서 GPU로 보내기
    if words["input_ids"].shape[1] < 2:  # 읽을 글자가 없으면
        raise ValueError("읽을 글자가 없어요")  # 멈추기
    with lock, torch.no_grad():  # GPU 차례 지키기
        sound = tts(**words).waveform[0].float().cpu().numpy()  # GPU로 목소리 만들기
    file = io.BytesIO()  # 빈 소리 파일 준비하기
    with wave.open(file, "wb") as wav:  # 소리 파일 쓰기 시작
        wav.setnchannels(1)  # 소리 줄기 하나
        wav.setsampwidth(2)  # 소리의 정밀도
        wav.setframerate(int(tts.config.sampling_rate * CUTE))  # 소리를 높여서 귀엽게 만들기
        wav.writeframes((np.clip(sound, -1, 1) * 32767).astype(np.int16).tobytes())  # 목소리 넣기
    return file.getvalue()  # 완성된 소리 파일 돌려주기


class Server(BaseHTTPRequestHandler):  # 웹 서버가 할 일을 정하기
    def reply(self, code, kind, body):  # 결과를 돌려주는 기능
        self.send_response(code)  # 성공인지 실패인지 알려주기
        self.send_header("Content-Type", kind)  # 결과의 종류 알려주기
        self.send_header("Content-Length", str(len(body)))  # 결과의 길이 알려주기
        self.end_headers()  # 안내 끝내기
        self.wfile.write(body)  # 결과 내용 보내기

    def error(self, code, text):  # 오류를 돌려주는 기능
        self.reply(code, "application/json; charset=utf-8", json.dumps({"error": text}).encode())  # 오류 글 보내기

    def do_GET(self):  # 누가 웹페이지를 열면
        if self.path.split("?")[0] not in ("/", "/voice.html"):  # 다른 파일을 달라고 하면
            return self.error(404, "없는 페이지예요")  # 보여주지 않기
        with open(PAGE, "rb") as file:  # 웹페이지 파일 열기
            self.reply(200, "text/html; charset=utf-8", file.read())  # 웹페이지 보여주기

    def do_POST(self):  # 웹페이지가 무언가를 부탁하면
        size = int(self.headers.get("Content-Length") or 0)  # 보낸 내용의 길이 확인하기
        if not 0 < size <= 2000000:  # 비어 있거나 너무 길면
            return self.error(413, "내용이 없거나 너무 길어요. 새로고침해 주세요")  # 거절하기
        data = self.rfile.read(size)  # 보낸 내용 읽기
        try:  # 아래를 시도하기
            if self.path == "/stt":  # 듣기를 부탁하면
                self.reply(200, "application/json; charset=utf-8", json.dumps({"text": listen(data)}).encode())  # 알아들은 글자 보내기
            elif self.path == "/chat":  # 대답을 부탁하면
                self.chat(json.loads(data)["messages"])  # AI에게 물어보기
            elif self.path == "/tts":  # 읽기를 부탁하면
                self.reply(200, "audio/wav", speak(str(json.loads(data)["text"])[:500]))  # 만든 목소리 보내기
            else:  # 그 밖의 부탁이면
                self.error(404, "없는 기능이에요")  # 거절하기
        except (ValueError, KeyError, TypeError):  # 내용이 이상하면
            self.error(400, "잘못된 요청이에요")  # 거절하기
        except RuntimeError as problem:  # GPU에서 문제가 생기면
            print("GPU 오류:", problem)  # 터미널에 이유 보여주기
            self.error(500, "GPU 오류가 났어요. 터미널을 확인해 주세요")  # 안내하기

    def chat(self, messages):  # AI에게 물어보는 기능
        question = {"model": MODEL, "stream": False, "think": False, "messages": messages}  # AI에게 보낼 내용 만들기
        request = urllib.request.Request(OLLAMA, json.dumps(question).encode(), {"Content-Type": "application/json"})  # 요청 준비하기
        try:  # 아래를 시도하기
            with opener.open(request, timeout=90) as answer:  # AI에게 보내고 답 기다리기
                body = answer.read()  # AI의 답 읽기
        except urllib.error.HTTPError as problem:  # AI가 오류를 알려주면
            return self.reply(problem.code, "application/json; charset=utf-8", problem.read())  # 그 오류 전달하기
        except OSError:  # AI에 연결이 안 되면
            return self.error(502, "AI가 꺼져 있거나 너무 느려요. Ollama를 확인해 주세요")  # 안내하기
        self.reply(200, "application/json; charset=utf-8", body)  # AI의 답 전달하기


print("듣기와 읽기를 돌리는 장치: " + NAMES[GPU])  # GPU로 도는지 보여주기
print("웹페이지가 켜졌어요: http://localhost:" + str(PORT))  # 주소 알려주기
ThreadingHTTPServer(("127.0.0.1", PORT), Server).serve_forever()  # 끌 때까지 계속 켜 두기
