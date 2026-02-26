import os
import dashscope

dashscope.base_http_api_url = 'https://dashscope-intl.aliyuncs.com/api/v1'
# 以上为新加坡地域base_url
messages = [
    {'role': 'system', 'content': 'You are a helpful assistant.'},
    {'role': 'user', 'content': 'who am i？'}
]
response = dashscope.Generation.call(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx"
    # 新加坡/弗吉尼亚和北京地域的API Key不同。获取API Key：https://www.alibabacloud.com/help/zh/model-studio/get-api-key
    #api_key=os.getenv('DASHSCOPE_API_KEY'),
    #api_key='sk-14ddc135ba854970ba32b75ccfc90921',
    # sg - sk-e4343b23415340d1b88b6cdb2da910f4
    api_key='sk-a53d679eaaf548e99ffaec3f83a302a0', 
    model="qwen3-max", # 此处以qwen-plus为例，可按需更换模型名称。模型列表：https://www.alibabacloud.com/help/zh/model-studio/getting-started/models
    messages=messages,
    result_format='message'
    )
print(response)


