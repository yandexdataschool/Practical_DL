Lecture slides: https://disk.yandex.ru/i/aW7TN8VQbUozRA

__Chatbots & RLHF:__
- Video (russian): [lecture](https://disk.yandex.ru/i/V2_1ND2HMEPeBg) and optional [lecture on task-driven chatbots](https://yadi.sk/i/4e_vqRDqwVGiFA)
- Hugging Face tutorial on RLHF (english) - https://www.youtube.com/watch?v=2MBJOuVq380
- Optional [lecture on conversation systems](https://disk.yandex.ru/i/XR1-8CghVOIK7A)

__Agents:__
- Video (Russian): [lecture](https://disk.yandex.ru/d/hrvoLN8SLSagDQ), [practice](https://disk.yandex.ru/d/LmilGGmf6PE7kg)
- From other courses (English): [Stanford CS230](https://www.youtube.com/watch?v=k1njvbBmfsw)


Optional assignment: [`./homework.ipynb`](./homework.ipynb)


On agents: here's a minimal version of HF smolagents tutorial that worked in colab:
```python
%pip install smolagents datasets langchain sentence-transformers faiss-cpu duckduckgo-search openai langchain-community --upgrade -q
%pip install bitsandbytes
%pip install ddgs

from huggingface_hub import notebook_login
notebook_login()  # will prompt you to authorize in browser

from smolagents import load_tool, CodeAgent, TransformersModel, DuckDuckGoSearchTool
model = TransformersModel(
    model_id="unsloth/Qwen3-4B-bnb-4bit",
    device_map="auto",
    apply_chat_template_kwargs={"enable_thinking": False},
    max_new_tokens=4096,
)
image_generation_tool = load_tool("m-ric/text-to-image", trust_remote_code=True)
search_tool = DuckDuckGoSearchTool()

agent = CodeAgent(model=model, tools=[
    # image_generation_tool,  # each tool is plugged into the system prompt as well
    search_tool,  
]) # you can also change allowed imports for python, e.g. allow sklearn

result = agent.run(
    "Print the first 100 fibonacci numbers.",   # runs custom code w/o search
    # or: "Who is the current US president?"    # searches the web
)
result
```

You can find more of their stuff here: https://smolagents.org/docs-category/tutorials/
