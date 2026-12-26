
import speech_recognition as sr
import pyttsx3


class VoiceAssistant:

    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.engine = pyttsx3.init()

        # Configure voice output
        self.engine.setProperty("rate", 160)
        self.engine.setProperty("volume", 1.0)

    # ======================================
    # SPEECH TO TEXT
    # ======================================

    def listen(self):

        try:
            microphones = sr.Microphone.list_microphone_names()

            if not microphones:
                print("No microphone detected!")
                return None

            with sr.Microphone() as source:

                print("Listening...")

                self.recognizer.adjust_for_ambient_noise(
                    source,
                    duration=1
                )

                audio = self.recognizer.listen(
                    source,
                    timeout=10,
                    phrase_time_limit=15
                )

                try:
                    query = self.recognizer.recognize_google(audio)

                    print("Customer said:", query)

                    return query

                except sr.UnknownValueError:
                    print("Sorry, I couldn't understand.")
                    return None

                except sr.RequestError as e:
                    print("Speech recognition error:", e)
                    return None

        except sr.WaitTimeoutError:
            print("No speech detected.")
            return None

        except OSError as e:
            print("Microphone error:", e)
            return None

    # ======================================
    # TEXT TO SPEECH
    # ======================================

    def speak(self, text):

        if not text:
            return

        try:
            print("Assistant:", text)

            self.engine.say(text)
            self.engine.runAndWait()

        except Exception as e:
            print("Text-to-speech error:", e)
