from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

def get_gemini_model(models: list = 
                     [
                        "gemini-3.5-flash"
                        ,"gemini-3.1-flash-lite"
                        ,"gemini-3.1-pro-preview"
                        ,"gemini-3-flash-preview"
                    ],
                    provider: str = "google-genai"
                    ,temp: float = 0.5
):
    errors = []
    for model_name in models:
        try:
            model = init_chat_model(
                model_name
                ,model_provider=provider
                ,temperature=temp
                ,timeout=600
            )
            return model

        except Exception as e:
            print(f"{model_name} failed")
            errors.append(
                f"{model_name}: {str(e)}"
            )

    raise RuntimeError(
        "No Gemini models available:\n"
        + "\n".join(errors)
    )

def test_gemini_model():
    model = get_gemini_model()
    response = model.invoke("Tell me one interesting fact about penguins.")
    return response

'''
if __name__ == "__main__":
    load_dotenv()
    test_response = test_gemini_model()
    print(test_response.text)'''

def get_vision_model(models: list = 
                     [
                        "qwen2.5vl:3b"
                        ,"qwen2.5vl:7b"
                    ]
                    ,temp: float = 0
):
    errors = []
    for model_name in models:
        try:
            model = ChatOllama(
                model=model_name
                ,temperature=temp
                ,timeout=600
            )
            return model

        except Exception as e:
            print(f"{model_name} failed")
            errors.append(
                f"{model_name}: {str(e)}"
            )

    raise RuntimeError(
        "No vision models available:\n"
        + "\n".join(errors)
    )