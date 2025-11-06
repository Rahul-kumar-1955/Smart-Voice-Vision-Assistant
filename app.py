# pyqt_app.py  (final refined version)
import sys, os, time, json, threading, random, cv2, numpy as np, matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime
from PyQt5 import QtWidgets, QtCore, QtGui

# Optional imports
try:
    import speech_recognition as sr
except Exception:
    sr = None
try:
    import pyttsx3
except Exception:
    pyttsx3 = None
try:
    from fer import FER
    FER_AVAILABLE = True
except Exception:
    FER_AVAILABLE = False

# ✅ NEW: Wikipedia library for Q&A
try:
    import wikipedia
except ImportError:
    os.system("pip install wikipedia")
    import wikipedia

API_KEY = ""  # Optional OpenAI key if you want AI fallback

MOOD_FILE = "mood_log.json"
LOG_FILE = "ai_log.json"

def timestamp(): return time.strftime("%H:%M:%S")
def safe_json_load(p, d):
    try:
        if os.path.exists(p): return json.load(open(p, "r", encoding="utf-8"))
    except: pass
    return d
def safe_json_save(p, d):
    try: json.dump(d, open(p, "w", encoding="utf-8"), indent=2)
    except: pass


class WorkerThread(QtCore.QThread):
    finished = QtCore.pyqtSignal(object, object)
    def __init__(self, name, func, *a, **kw):
        super().__init__(); self.name, self.func, self.a, self.kw = name, func, a, kw
    def run(self):
        try: self.finished.emit(self.name, ("ok", self.func(*self.a, **self.kw)))
        except Exception as e: self.finished.emit(self.name, ("error", str(e)))


class AssistantGUI(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🤖 Smart Voice & Vision Assistant")
        self.setMinimumSize(900, 600)
        self.camera_on, self.cap, self._last_frame = False, None, None
        self.query_history, self.query_counter = [], Counter()
        self.voice_mode = True
        self.recognizer = sr.Recognizer() if sr else None
        self.engine = pyttsx3.init() if pyttsx3 else None
        self.emotion_detector = FER(mtcnn=False) if FER_AVAILABLE else None
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
        self.threads = []
        self.init_ui()

    # ---------------- UI ----------------
    def init_ui(self):
        main = QtWidgets.QHBoxLayout(self)
        sidebar = QtWidgets.QVBoxLayout()
        self.listen_btn = self.make_btn("🎤  Listen", self.listen_and_send)
        self.camera_btn = self.make_btn("📷  Camera", self.toggle_camera)
        self.mood_btn = self.make_btn("🎭  Mood", self.analyze_emotion)
        self.mood_chart_btn = self.make_btn("📈  Mood Chart", self.show_mood_chart)
        self.history_btn = self.make_btn("📜  History", self.show_history)
        self.summary_btn = self.make_btn("🧭  Daily Summary", self.daily_summary)
        self.settings_btn = self.make_btn("⚙️  Settings", self.open_settings)
        for b in [self.listen_btn, self.camera_btn, self.mood_btn,
                  self.mood_chart_btn, self.history_btn, self.summary_btn, self.settings_btn]:
            sidebar.addWidget(b)
        sidebar.addStretch()

        right = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("Ask anything...")
        title.setAlignment(QtCore.Qt.AlignCenter)
        title.setStyleSheet("font-size:20px; font-weight:600;")
        right.addWidget(title)

        input_row = QtWidgets.QHBoxLayout()
        self.query_input = QtWidgets.QLineEdit(); self.query_input.setPlaceholderText("Type your question...")
        self.query_input.returnPressed.connect(self.on_send_clicked)
        send_btn = QtWidgets.QPushButton("Send"); send_btn.clicked.connect(self.on_send_clicked)
        input_row.addWidget(self.query_input, 1); input_row.addWidget(send_btn)
        right.addLayout(input_row)

        self.log_area = QtWidgets.QTextEdit(); self.log_area.setReadOnly(True)
        right.addWidget(self.log_area, 1)

        self.video_label = QtWidgets.QLabel(); self.video_label.setStyleSheet("background:black;")
        self.video_label.setVisible(False)
        right.addWidget(self.video_label)

        main.addLayout(sidebar, 1)
        main.addLayout(right, 3)
        self.append_log("💡 Assistant ready.")

    def make_btn(self, text, fn):
        b = QtWidgets.QPushButton(text)
        b.setStyleSheet("padding:10px; background:#0b76d1; color:white; border-radius:8px;")
        b.clicked.connect(fn)
        return b

    def append_log(self, text, tag=None):
        ts = timestamp()
        self.log_area.append(f"[{ts}] {tag or ''} {text}")
        self.log_area.verticalScrollBar().setValue(self.log_area.verticalScrollBar().maximum())

    # ---------------- Voice / Text ----------------
    def listen_and_send(self):
        if not sr: return self.append_log("SpeechRecognition not installed.")
        t = threading.Thread(target=self._listen_thread, daemon=True)
        t.start()

    def _listen_thread(self):
        try:
            with sr.Microphone() as src:
                self.append_log("Listening...", "🎧")
                self.recognizer.adjust_for_ambient_noise(src, duration=0.5)
                audio = self.recognizer.listen(src, phrase_time_limit=6)
                text = self.recognizer.recognize_google(audio, language='en-in')
                QtCore.QMetaObject.invokeMethod(self, "_send_text", QtCore.Qt.QueuedConnection, QtCore.Q_ARG(str, text))
        except Exception as e:
            self.append_log(f"Speech error: {e}")

    @QtCore.pyqtSlot(str)
    def _send_text(self, text):
        self.query_input.setText(text)
        self.on_send_clicked()

    def speak(self, t):
        if self.engine and self.voice_mode:
            try: self.engine.say(t); self.engine.runAndWait()
            except: pass

    # ---------------- Query ----------------
    def on_send_clicked(self):
        text = self.query_input.text().strip()
        if not text: return
        self.append_log(text, "🧑")
        self.query_history.append(text); self.query_counter[text]+=1
        self.query_input.clear()
        thread = WorkerThread("query", self.query_answer, text)
        thread.finished.connect(self._query_finished)
        self.threads.append(thread); thread.start()

    def query_answer(self, text):
        # 1️⃣ Try Wikipedia
        try:
            wikipedia.set_lang("en")
            ans = wikipedia.summary(text, sentences=2)
            self.post_answer(ans)
            return ans
        except Exception:
            pass
        # 2️⃣ AI Fallback (optional)
        if API_KEY:
            try:
                import openai
                openai.api_key = API_KEY
                response = openai.ChatCompletion.create(model="gpt-3.5-turbo",
                    messages=[{"role":"user","content":text}])
                ans = response.choices[0].message["content"]
                self.post_answer(ans)
                return ans
            except Exception as e:
                self.append_log(f"AI error: {e}")
        # 3️⃣ Final fallback
        self.post_answer("Sorry, I couldn't find anything on that topic.")
        return None

    def post_answer(self, ans):
        QtCore.QMetaObject.invokeMethod(self, "_append_from_thread",
                                        QtCore.Qt.QueuedConnection,
                                        QtCore.Q_ARG(str, ans),
                                        QtCore.Q_ARG(str, "🤖"))
        self.speak(ans)

    @QtCore.pyqtSlot(str, str)
    def _append_from_thread(self, text, tag):
        self.append_log(text, tag)

    def _query_finished(self, name, result):
        s,p = result
        if s!="ok": self.append_log(f"Error: {p}")

    # ---------------- Camera / Emotion ----------------
    def toggle_camera(self):
        if not self.camera_on:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened(): return self.append_log("Camera error.")
            self.camera_on=True; self.video_label.setVisible(True)
            self.timer = QtCore.QTimer(); self.timer.timeout.connect(self.update_frame); self.timer.start(30)
            self.append_log("📷 Camera started.")
        else: self._stop_camera()

    def _stop_camera(self):
        if hasattr(self,"timer"): self.timer.stop()
        if self.cap: self.cap.release()
        self.cap=None; self.camera_on=False; self.video_label.setVisible(False)
        self.append_log("Camera stopped.")

    def update_frame(self):
        if not self.cap: return
        ret, f = self.cap.read(); 
        if not ret: return
        self._last_frame=f
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        h,w,ch=rgb.shape; qimg=QtGui.QImage(rgb.data,w,h,ch*w,QtGui.QImage.Format_RGB888)
        self.video_label.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio))

    def analyze_emotion(self):
        t = WorkerThread("emo", self._detect_emotion)
        t.finished.connect(self._emotion_done)
        self.threads.append(t); t.start()

    def _detect_emotion(self):
        frame = self._last_frame
        if frame is None:
            c=cv2.VideoCapture(0); ret,frame=c.read(); c.release()
            if not ret: raise RuntimeError("No frame for emotion.")
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        if self.emotion_detector:
            res=self.emotion_detector.detect_emotions(rgb)
            if res:
                em=max(res[0]["emotions"].items(), key=lambda x:x[1])
                return {"emotion":em[0],"confidence":em[1]}
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        smiles=self.smile_cascade.detectMultiScale(gray,1.7,20)
        return {"emotion":"happy" if len(smiles)>0 else "neutral","confidence":0.8}

    def _emotion_done(self,name,res):
        s,p=res
        if s=="ok":
            e=p["emotion"]; c=p["confidence"]
            self.append_log(f"Emotion: {e} ({c:.2f})","🧠")
            self.save_mood(e); self.speak(f"You seem {e}")
        else: self.append_log(f"Error: {p}")

    def save_mood(self,e):
        d=safe_json_load(MOOD_FILE,[]); d.append({"time":timestamp(),"emotion":e}); safe_json_save(MOOD_FILE,d)

    def show_mood_chart(self):
        d=safe_json_load(MOOD_FILE,[])
        if not d: return QtWidgets.QMessageBox.information(self,"Mood","No data.")
        c=Counter([x["emotion"] for x in d])
        plt.bar(c.keys(),c.values()); plt.title("Mood Tracker"); plt.show()

    def show_history(self):
        if not self.query_history: return QtWidgets.QMessageBox.information(self,"History","No searches yet.")
        msg="\n".join(f"{i+1}. {q}" for i,q in enumerate(self.query_history))
        QtWidgets.QMessageBox.information(self,"History",msg)

    def daily_summary(self):
        d=datetime.now().strftime("%A, %B %d, %Y")
        moods=safe_json_load(MOOD_FILE,[])
        mood=Counter([x["emotion"] for x in moods]).most_common(1)
        m=mood[0][0] if mood else "neutral"
        quote=random.choice([
            "Believe in yourself.","Success is not final.","Stay positive.","Dream big."])
        self.append_log(f"📅 {d}\n🧠 Mood: {m}\n💬 {quote}")
        self.speak(f"Today is {d}. You seem {m}. {quote}")

    def open_settings(self):
        d=QtWidgets.QDialog(self); d.setWindowTitle("Settings"); l=QtWidgets.QVBoxLayout(d)
        chk=QtWidgets.QCheckBox("Enable voice"); chk.setChecked(self.voice_mode)
        chk.stateChanged.connect(lambda s:setattr(self,"voice_mode",bool(s))); l.addWidget(chk)
        clear=QtWidgets.QPushButton("Clear Data"); clear.clicked.connect(self.clear_logs); l.addWidget(clear)
        exitb=QtWidgets.QPushButton("Exit"); exitb.clicked.connect(self.close); l.addWidget(exitb); l.addStretch(); d.exec_()

    def clear_logs(self):
        safe_json_save(MOOD_FILE,[]); safe_json_save(LOG_FILE,[]); self.log_area.clear()
        self.query_history.clear(); self.query_counter.clear(); self.append_log("Cleared data.")

    def closeEvent(self,e):
        if self.camera_on: self._stop_camera()
        for t in self.threads:
            try:t.terminate()
            except:pass
        e.accept()


if __name__=="__main__":
    app=QtWidgets.QApplication(sys.argv)
    w=AssistantGUI(); w.show()
    sys.exit(app.exec_())
