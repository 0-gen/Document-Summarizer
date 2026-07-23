from pathlib import Path
from langchain_core.documents import Document
from src.models.llm import get_vision_model
from src.prompts.prompts import get_image_prompt
from PIL import Image

from PIL import Image


def describe_image(
    image_path,
    vision_model
):
    """
    Generate a textual description of an image
    using a vision-language model.
    """

    image = Image.open(image_path)
    prompt = get_image_prompt()


    response = vision_model.invoke(
        [
            {
                "role": "user",
                "content": prompt
            },
            {
                "type": "image",
                "image": image
            }
        ]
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
    for file in Path(path).glob("*"):
        if file.suffix.lower() not in supported_types:
            continue

        if verbose:
            print(f"Loading: {file.name}")
            print(f"Path: {Path(file)}")

        description = describe_image(Path(file), get_vision_model())

        documents.append(Document(
            page_content=description
            ,metadata={"source": file.name,
                       "type": "image"}
        ))



        if verbose:
            print(f"Loaded {len(documents)} images")

    return documents


