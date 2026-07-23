from pathlib import Path
from base64 import b64encode
from src.models.llm import get_vision_model
from src.prompts.prompts import get_image_prompt
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document

def describe_image(
    image_path
    ,vision_model
):
    """
    Generate a textual description of an image
    using a vision-language model.
    """

    image_path = Path(image_path)

    # Determine mime type
    suffix = image_path.suffix.lower()

    if suffix == ".png":
        mime = "image/png"
    else:
        mime = "image/jpeg"


    # Convert image to base64
    with open(image_path, "rb") as f:
        image_data = b64encode(
            f.read()
        ).decode("utf-8")


    image_url = (
        f"data:{mime};base64,{image_data}"
    )


    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": get_image_prompt()
            },
            {
                "type": "image_url",
                "image_url": image_url
            }
        ]
    )


    response = vision_model.invoke(
        [message]
    )

    return response.content

def load_image(path: str
               ,verbose: bool = False):
    """
    Load an image from the specified path.

    Args:
        image_path (str): The path to the image file.

    """
    documents = []
    supported_types = [".png", ".jpg", ".jpeg"]

    vision_model = get_vision_model() #Preload vision model

    for file in Path(path).glob("*"):
        if file.suffix.lower() not in supported_types:
            continue
        
        if verbose:
            print(f"Loading: {file.name}")
            print(f"Path: {Path(file)}")

        description = describe_image(Path(file), vision_model)

        documents.append(Document(
            page_content=description
            ,metadata={"source": file.name,
                       "type": "image"}
        ))


        if verbose:
            print(f"Loaded {len(documents)} images")


    return documents


