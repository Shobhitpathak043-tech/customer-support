
# main.py

from agents import CustomerSupportAgents
from voice_assistant import VoiceAssistant


def main():

    print("=" * 65)

    print("AI CUSTOMER SUPPORT SYSTEM")

    print("Gemini + Agentic AI + RAG + ChromaDB")

    print("=" * 65)

    system = CustomerSupportAgents()

    voice = VoiceAssistant()

    print("\nInitializing RAG...")

    system.rag.index_pdfs()

    while True:

        print("\n1. Text Chat")

        print("2. Voice Assistant")

        print("3. Upload PDF instructions")

        print("4. Rebuild PDF index")

        print("5. Exit")

        choice = input("\nSelect option: ").strip()

        if choice == "1":

            while True:

                query = input("\nCustomer: ").strip()

                if query.lower() in ["exit", "back"]:

                    break

                if not query:

                    continue

                result = system.process_query(query)

                print("\nFINAL RESPONSE:")

                print(result["answer"])

        elif choice == "2":

            while True:

                query = voice.listen()

                if query is None:

                    continue

                if query.lower() in [
                    "exit", "stop", "quit"
                ]:

                    break

                result = system.process_query(query)

                print("\nFINAL RESPONSE:")

                print(result["answer"])

                voice.speak(result["answer"])

        elif choice == "3":

            print(
                "\nCopy your PDFs into the rag/pdfs folder."
            )

            print(
                "Then select option 4 to index them."
            )

        elif choice == "4":

            system.rag.index_pdfs()

        elif choice == "5":

            print("Thank you. Goodbye!")

            break

        else:

            print("Invalid option.")


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nApplication stopped.")
