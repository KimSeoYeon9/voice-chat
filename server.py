# 이 파일은 웹페이지를 보여주고, 듣기(STT) -> 대답(AI) -> 읽기(TTS)를 GPU로 처리해 줘요
import base64  # 소리를 글자와 함께 보낼 수 있게 바꾸는 도구
import io  # 소리 파일을 메모리에서 만드는 도구
import json  # 데이터를 주고받는 형식을 다루는 도구
import os  # 파일 위치를 찾는 도구
import queue  # 만든 문장을 순서대로 줄 세우는 도구
import re  # 문장이 끝나는 곳을 찾는 도구
import threading  # 여러 일을 동시에 하게 하는 도구
import time  # 걸린 시간을 재는 도구
import urllib.error  # 연결 오류를 다루는 도구
import urllib.request  # AI에게 요청을 보내는 도구
import uuid  # 대화마다 번호표를 만드는 도구
import wave  # 소리 파일(wav)을 만드는 도구
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # 웹 서버를 만드는 도구

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # 맥 GPU가 못 하는 계산만 CPU에 맡기기
import numpy as np  # 소리를 숫자로 다루는 도구
import torch  # GPU로 계산하는 도구
import uroman  # 한글을 소리 나는 대로 영어 글자로 바꾸는 도구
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
roman = uroman.Uroman()  # 한글 읽는 도구를 미리 한 번만 불러오기 (말할 때마다 부르면 3초씩 걸림)
tts.speaking_rate = tts.speaking_rate / CUTE  # 목소리를 높이면 말이 빨라지니까 미리 천천히 말하게 하기


def listen(data):  # 목소리를 글자로 바꾸는 기능 (STT)
    sound = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768  # 받은 소리를 숫자로 바꾸기
    if len(sound) < 4800 or np.abs(sound).max() < 0.01:  # 너무 짧거나 조용하면
        return ""  # 아무 말도 안 한 것으로 하기
    with lock:  # GPU 차례 지키기
        result = stt({"array": sound, "sampling_rate": 16000}, generate_kwargs={"language": "korean", "task": "transcribe"})  # GPU로 한국어 알아듣기
    return result["text"].strip()  # 알아들은 글자 돌려주기


def speak(text):  # 글자를 목소리로 바꾸는 기능 (TTS)
    words = tts_words(roman.romanize_string(text), return_tensors="pt").to(GPU)  # 글자를 준비해서 GPU로 보내기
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


jobs = {}  # 지금 만들고 있는 대답들을 번호표별로 담는 곳


def make_answer(messages, line):  # 대답을 한 문장씩 만들어 줄 세우는 기능
    start = time.time()  # 시작한 시각 기억하기
    question = {"model": MODEL, "stream": True, "think": False, "keep_alive": "60m", "options": {"num_predict": 200}, "messages": messages}  # AI에게 보낼 내용 만들기
    request = urllib.request.Request(OLLAMA, json.dumps(question).encode(), {"Content-Type": "application/json"})  # 요청 준비하기

    def add(sentence):  # 문장 하나를 목소리로 만들어 줄에 넣는 기능
        try:  # 아래를 시도하기
            sound = base64.b64encode(speak(sentence)).decode()  # 목소리 만들기
        except ValueError:  # 읽을 글자가 없으면
            sound = ""  # 소리 없이 글자만 보내기
        line.put({"text": sentence, "sound": sound})  # 줄에 넣기
        print("  문장 완성까지 %.1f초" % (time.time() - start))  # 걸린 시간 보여주기

    try:  # 아래를 시도하기
        text = ""  # 아직 문장이 안 된 글자를 담는 곳
        with opener.open(request, timeout=90) as answer:  # AI에게 보내기
            for piece in answer:  # AI가 글자를 만들 때마다 받기
                data = json.loads(piece)  # 받은 내용 읽기
                if data.get("error"):  # AI가 오류를 알려주면
                    raise RuntimeError(data["error"])  # 멈추기
                text += data.get("message", {}).get("content", "")  # 새 글자 이어 붙이기
                while found := re.search(r"[.!?~…\n]+\s+", text):  # 문장이 끝났으면
                    sentence, text = text[:found.end()].strip(), text[found.end():]  # 끝난 문장만 떼어내기
                    if sentence:  # 빈 문장이 아니면
                        add(sentence)  # 바로 목소리로 만들기
        if text.strip():  # 남은 글자가 있으면
            add(text.strip())  # 마지막 문장도 만들기
        line.put({"done": True})  # 다 끝났다고 알리기
    except urllib.error.HTTPError as problem:  # AI가 요청을 거절하면
        line.put({"error": problem.read().decode(errors="replace")[:300]})  # 이유 알려주기
    except OSError:  # AI에 연결이 안 되면
        line.put({"error": "AI가 꺼져 있거나 너무 느려요. Ollama를 확인해 주세요"})  # 안내하기
    except Exception as problem:  # 그 밖의 문제가 생기면
        print("오류:", problem)  # 터미널에 이유 보여주기
        line.put({"error": "대답을 만들다 문제가 생겼어요. 터미널을 확인해 주세요"})  # 안내하기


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
                start = time.time()  # 시작한 시각 기억하기
                heard = listen(data)  # 알아듣기
                print("  듣기 %.1f초" % (time.time() - start))  # 걸린 시간 보여주기
                self.reply(200, "application/json; charset=utf-8", json.dumps({"text": heard}).encode())  # 알아들은 글자 보내기
            elif self.path == "/chat":  # 대답을 부탁하면
                messages = json.loads(data)["messages"]  # 대화 내용 꺼내기
                now = time.time()  # 지금 시각
                for old in [key for key, job in list(jobs.items()) if now - job[1] > 300]:  # 5분 넘게 안 가져간 대답은
                    jobs.pop(old, None)  # 버리기
                ticket = uuid.uuid4().hex  # 번호표 만들기
                jobs[ticket] = (queue.Queue(), now)  # 문장을 줄 세울 곳 만들기
                threading.Thread(target=make_answer, args=(messages, jobs[ticket][0]), daemon=True).start()  # 뒤에서 대답 만들기 시작
                self.next_sentence(ticket)  # 첫 문장이 되면 바로 보내기
            elif self.path == "/next":  # 다음 문장을 부탁하면
                self.next_sentence(json.loads(data)["ticket"])  # 다음 문장 보내기
            else:  # 그 밖의 부탁이면
                self.error(404, "없는 기능이에요")  # 거절하기
        except (ValueError, KeyError, TypeError):  # 내용이 이상하면
            self.error(400, "잘못된 요청이에요")  # 거절하기
        except RuntimeError as problem:  # GPU에서 문제가 생기면
            print("GPU 오류:", problem)  # 터미널에 이유 보여주기
            self.error(500, "GPU 오류가 났어요. 터미널을 확인해 주세요")  # 안내하기

    def next_sentence(self, ticket):  # 다음 문장을 보내는 기능
        if ticket not in jobs:  # 모르는 번호표면
            return self.error(404, "대답을 찾을 수 없어요")  # 거절하기
        try:  # 아래를 시도하기
            result = jobs[ticket][0].get(timeout=90)  # 문장이 완성될 때까지 기다리기
        except queue.Empty:  # 너무 오래 걸리면
            result = {"error": "대답이 너무 오래 걸려요. 다시 말해 주세요"}  # 안내하기
        if "text" not in result:  # 끝났거나 오류면
            jobs.pop(ticket, None)  # 번호표 버리기
        if "error" in result:  # 오류면
            return self.error(502, result["error"])  # 오류 보내기
        self.reply(200, "application/json; charset=utf-8", json.dumps({**result, "ticket": ticket}).encode())  # 문장과 목소리 보내기


print("빨리 대답하려고 미리 준비하는 중이에요")  # 안내하기
try:  # 아래를 시도하기
    listen((np.sin(np.arange(16000) / 9) * 9000).astype(np.int16).tobytes())  # 듣기 모델 깨우기
    speak("안녕하세요")  # 읽기 모델 깨우기
    warm = {"model": MODEL, "messages": [], "keep_alive": "60m"}  # AI를 깨우고 60분 동안 켜 두라는 내용
    opener.open(urllib.request.Request(OLLAMA, json.dumps(warm).encode(), {"Content-Type": "application/json"}), timeout=90).read()  # AI 깨우기
except OSError:  # AI에 연결이 안 되면
    print("Ollama가 아직 꺼져 있어요. Ollama를 켜 주세요")  # 안내하기
print("듣기와 읽기를 돌리는 장치: " + NAMES[GPU])  # GPU로 도는지 보여주기
print("웹페이지가 켜졌어요: http://localhost:" + str(PORT))  # 주소 알려주기
ThreadingHTTPServer(("127.0.0.1", PORT), Server).serve_forever()  # 끌 때까지 계속 켜 두기
