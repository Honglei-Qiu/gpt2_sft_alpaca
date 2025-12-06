from __future__ import annotations
import os

# 在 import transformers 之前设置！
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

from typing import Tuple,Any,Iterable
from typing import Callable, List, Dict
from dataclasses import dataclass
import torch
from trl.models.utils import ChatMlSpecialTokens
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.optim import AdamW
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.data import DataCollatorForLanguageModeling
from torch.utils.tensorboard import SummaryWriter
from datasets import load_dataset
from torch.utils.data import Dataset,DataLoader

# 该函数主要负责修正model和tokenizer来适应新的chat模板
def setup_chat_format(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        resize_to_multiple_of: int = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
        主要是添加特殊的tokens，然后扩充embeddings
        Setup chat format by adding special tokens to the tokenizer, setting the correct format, and extending the embedding layer of the model based on the new special tokens.

        Args:
          model (`~transformers.PreTrainedModel`): The model to be modified.
          tokenizer (`~transformers.PreTrainedTokenizer`): The tokenizer to be modified.
        Returns:
          model (`~transformers.PreTrainedModel`): The modified model.
          tokenizer (`~transformers.PreTrainedTokenizer`): The modified tokenizer.
    """
    chat_format = ChatMlSpecialTokens()
    tokenizer.eos_token = chat_format.eos_token
    tokenizer.pad_token = chat_format.pad_token
    tokenizer.bos_token = chat_format.bos_token
    tokenizer.add_special_tokens({"additional_special_tokens": [chat_format.bos_token, chat_format.eos_token]})

    tokenizer.chat_template = chat_format.chat_template
    # 向上对齐64的倍数，加速GPU计算
    model.resize_token_embeddings(
        len(tokenizer), pad_to_multiple_of=resize_to_multiple_of if resize_to_multiple_of is not None else None
    )

    if getattr(model, "config", None) is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.bos_token_id = tokenizer.bos_token_id
        model.config.eos_token_id = tokenizer.eos_token_id

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.bos_token_id = tokenizer.bos_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


# 设置数据集,调整为<im_start><im_end>这种形式
def alpaca_formatting_func(sample: dict, tokenizer: AutoTokenizer):
    """
       :param sample:
       {
           "instruction": str,
           "input": str,
           "output": str
       }
    """
    if "input" in sample and sample["input"] != "":
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately complete the request.

        {sample["instruction"]}.Here are the inputs:{sample["input"]}"""
    else:
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.
        {sample["instruction"]}"""

    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": sample["output"]}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False)

    return text


# tokenizer这些samples，转换成input id，mask这些
def tokenize_dataset(samples: Iterable[Any],
                     tokenizer: AutoTokenizer,
                     formatting_func: Callable,
                     max_length: int = 1024,
                     add_special_tokens: bool = False):
    texts = [formatting_func(sample) for sample in samples]
    loop = tqdm(enumerate(texts), total=len(texts))
    loop.set_description("Tokenizing")
    encodings = []
    for _, text in loop:
        if max_length > 0:
            encoding = tokenizer.encode(text, return_tensors="pt", max_length=max_length, truncation=True,
                                        add_special_tokens=add_special_tokens) \
                .squeeze()
        else:
            encoding = tokenizer.encode(text, return_tensors="pt", add_special_tokens=add_special_tokens) \
                .squeeze()
        encodings.append(encoding)

    return encodings


def padding_handler(encodings: List[torch.Tensor]):
    return encodings


def packed_handler(encodings: List[torch.Tensor], max_length: int):
    encoding = torch.cat(encodings, dim=0)

    encodings = []
    for i in range(0, encoding.size(0), max_length):
        encodings.append(encoding[i:i + max_length])

    return encodings


def concat_handler(encodings: List[torch.Tensor], max_length: int):
    encodings = sorted(encodings, key=lambda x: x.shape[0], reverse=True)
    encodings_concated = []
    i = 0
    j = len(encodings) - 1
    current = encodings[i]
    while i < j:
        right_one = encodings[j]
        if current.shape[0] + right_one.shape[0] <= max_length:
            current = torch.cat([current, right_one], dim=0)
            j -= 1
        else:
            encodings_concated.append(current)
            i += 1
            current = encodings[i]

    encodings_concated.append(current)
    encodings = encodings_concated
    return encodings


# 自定义的数据集类别,最后结果就是inputs_id
class GeneralDataset(Dataset):
    def __init__(self,
                 samples: List[Dict[str, str]],
                 tokenizer: AutoTokenizer,
                 formatting_func: callable,
                 max_length: int,
                 mode: str = "padding",
                 add_special_tokens: bool = False):

        if mode == "packed":
            encodings = tokenize_dataset(samples, tokenizer, formatting_func, -1, add_special_tokens)
            encodings = packed_handler(encodings, max_length)
        else:
            encodings = tokenize_dataset(samples, tokenizer, formatting_func, max_length, add_special_tokens)

            if mode == "concat":
                encodings = concat_handler(encodings, max_length)
            elif mode == "padding":
                encodings = padding_handler(encodings)
            else:
                raise ValueError("Invalid mode: {}".format(mode))

        inputs = []
        for encoding in encodings:
            inputs.append({
                "input_ids": encoding,
                "attention_mask": torch.ones_like(encoding)
            })

        self.inputs = inputs

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


epoch = 100
max_steps = 10000
save_step = 300
batch_size = 16
learning_rate = 1e-4
warmup_steps = 1000
eps = 1e-8
context_length = 256
mode = "padding"
train_split_ratio = 0.9

device = "cuda:0"
save_dir = "./sft"
model_path = "gpt2"
model = AutoModelForCausalLM.from_pretrained(model_path, device_map={"": device})
tokenizer = AutoTokenizer.from_pretrained(model_path)
model, tokenizer = setup_chat_format(model, tokenizer)
model.to(device)

samples = load_dataset("yahma/alpaca-cleaned", "default", split="train")


def formatting_func(examples):
    return alpaca_formatting_func(examples, tokenizer)


train_samples = samples.select(range(int(len(samples) * train_split_ratio)))
val_samples = samples.select(range(int(len(samples) * train_split_ratio), len(samples)))

trainset = GeneralDataset(train_samples, tokenizer, formatting_func, context_length, mode, add_special_tokens=False)
valset = GeneralDataset(val_samples, tokenizer, formatting_func, context_length, mode="padding",
                        add_special_tokens=False)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=False, collate_fn=data_collator)
valloader = DataLoader(valset, batch_size=batch_size, shuffle=False, collate_fn=data_collator)

optimizer = AdamW(model.parameters(), lr=learning_rate, eps=eps)
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)
scaler = torch.cuda.amp.GradScaler()
writer = SummaryWriter()


def val(step: int, model, valloader):
    model.eval()
    loop = tqdm(enumerate(valloader), total=len(valloader), leave=False)
    val_total_loss = 0
    loop.set_description("Validation")
    for i, batch in loop:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        val_total_loss += loss.item()

    print(f"Step{step}Validation loss", val_total_loss)
    return val_total_loss / len(valloader)


def train_epoch(epoch, step, model, trainloader, valloader, optimizer, scheduler):
    model.train()
    loop = tqdm(enumerate(trainloader), total=len(trainloader), leave=False)
    train_total_loss = 0
    best_val = (0, 1e9)
    for i, batch in loop:
        step += 1
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = input_ids.clone()

        labels[attention_mask == 0] = -100

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(dtype=torch.float16, enabled=True):
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        scheduler.step()

        train_total_loss += loss.item()
        loop.set_description(f"Epoch{epoch}|Step{step}-loss:{(train_total_loss / (i + 1)):.4f}")

        if (i + 1) % save_step == 0 or step >= max_steps:
            writer.add_scalar("Loss/train", train_total_loss / (i + 1), step + 1)
            writer.add_scalar("learning_rate", scheduler.get_last_lr()[0], step + 1)

            val_loss = val(epoch, model, valloader)
            writer.add_scalar("Loss/val", val_loss, step + 1)

            if val_loss < best_val[1]:
                best_val = (step, val_loss)
                model.save_pretrained(f"{save_dir}/gpt2_{model}_best")
                tokenizer.save_pretrained(f"{save_dir}/gpt2_{model}_best")

            model.train()

        if step >= max_steps:
            print("Max steps reached")
            val_loss = val(epoch, model, valloader)
            if val_loss < best_val[1]:
                best_val = (step, val_loss)
                model.save_pretrained(f"{save_dir}/gpt2-{mode}-best")
                tokenizer.save_pretrained(f"{save_dir}/gpt2-{mode}-best")

            exit(0)


if __name__ == "__main__":
    step = 0
    for epoch in range(epoch):
        train_epoch(epoch, step, model, trainloader, valloader, optimizer, scheduler)
        step = len(trainloader) * (epoch + 1)

    writer.close()

# lm-eval --model hf --model_args pretrained=./sft/gpt2-padding-best --task hellaswag
