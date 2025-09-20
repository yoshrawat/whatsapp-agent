import base64
import logging
import os
from typing import Optional, Union

from ai_companion.core.exceptions import ImageToTextError
from ai_companion.settings import settings

from groq import Groq

class ImageToText:
    '''Class to convert images to text using Groq API.'''

    REQUIRES_ENV_VARS = ["GROQ_API_KEY"]

    def __init__(self):
        '''Initialize the ImageToText class with Groq API key.'''
        self._validate_env_vars()
        self._client = Optional[Groq] = None
        self.logger = logging.getLogger(__name__)

    def _validate_env_vars(self) -> None:
        '''Validate that all required environment variables are set.'''
        missing_vars = [var for var in self.REQUIRES_ENV_VARS if not getattr(settings, var, None)]
        if missing_vars:
            raise ImageToTextError(f"Missing required environment variables: {', '.join(missing_vars)}")
        
    @property
    def client(self) -> Groq:
        '''Lazily initialize and return the Groq client.'''
        if self._client is None:
            self._client = Groq(api_key=settings.GROQ_API_KEY)
        return self._client
    
    async def image_to_text(self, image: Union[str, bytes], prompt: str = "") -> str:
        '''
        Convert an image to text using Groq API.

        Args:
            image (Union[str, bytes]): The image to convert, either as a file path or bytes.
            prompt (str): Optional prompt to guide the image analysis.
        Returns:
            str: The converted text from the image.
        '''

        try:
            if isinstance(image, str):
                if not os.path.isfile(image):
                    raise ImageToTextError(f"Image file not found: {image}")
                with open(image, "rb") as img_file:
                    image_data = img_file.read()
            elif isinstance(image, bytes):
                image_data = image
            else:
                raise ImageToTextError("Image must be a file path or bytes.")

            encoded_image = base64.b64encode(image_data).decode("utf-8")
            if not prompt:
                prompt = "Please describe what you see in this image in detail."

            groq_prompt = f"Describe the content of the image in detail. {prompt}"
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                        },
                    ],
                }
            ]

            response = self.client.chat.completions.create(
                model=settings.ITT_MODEL_NAME,
                messages=messages,
                max_tokens=1000,
            )

            if response and 'choices' in response and len(response['choices']) > 0:
                descrition = response['choices'][0]['message']['content']
                self.logger.debug(f"Image to text response: {descrition}")
                return descrition
            else:
                raise ImageToTextError("No response from Groq vision model.")
        except Exception as e:
            self.logger.error(f"Error in image_to_text: {e}")
            raise ImageToTextError(f"Failed to convert image to text: {e}") from e

