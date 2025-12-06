gpt2_sft是跟着https://seanwangjs.github.io/2024/08/20/llm-fintune-instruct.html进行学习的

这是我的第一个正式微调项目，像以前的微调项目都是类似于图像分类这种，很easy，然且也没有好好看代码

现在有时间了，然后沉淀一下自己的大模型sft技术，了解一下要怎么做

在这个项目中，主要是先完成一个数据处理与model的扩展
然后设定相应的参数以及数据集加载器等开始gpt2模型的sft微调

数据集是alpaca数据集，52k，GPT2模型270M，刚好适合本地跑