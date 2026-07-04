"""
Dataset Loading and Collation
===============================
Loads audio from HuggingFace, resamples to 16kHz, tokenizes text.
Identical to original — data pipeline is independent of quantization.
"""

import os
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
from tokenizer import get_tokenizer
import config
from datasets import load_dataset, Audio


class HuggingFaceSpeechDataset(Dataset):
    """Dataset class for HuggingFace speech datasets."""
    def __init__(self, dataset_name, tokenizer, sample_rate=16000,
                 split="train", transform=None, max_examples=None,
                 max_text_length=None):
        dataset = load_dataset(dataset_name)

        if hasattr(dataset, 'keys'):
            if split in dataset:
                self.dataset = dataset[split]
            else:
                available_splits = list(dataset.keys())
                if available_splits:
                    self.dataset = dataset[available_splits[0]]
                else:
                    raise ValueError(f"No splits in dataset {dataset_name}")
        else:
            self.dataset = dataset

        # Prevent auto-decoding by datasets library which requires torchcodec
        self.dataset = self.dataset.cast_column("audio", Audio(decode=False))

        # Filtering for overfit/debug
        if max_text_length is not None or max_examples is not None:
            filtered_indices = []
            count = 0
            for i in range(len(self.dataset)):
                item = self.dataset[i]
                text = item.get("text", item.get("transcription",
                                item.get("sentence", "")))
                if text is None:
                    text = ""

                if max_text_length is not None and len(text) > max_text_length:
                    if i % 100 == 0:
                        print(f"Skipping index {i}, len {len(text)} > "
                              f"{max_text_length}: '{text[:20]}...'")
                    continue

                print(f"Found suitable example at {i}: '{text}' "
                      f"(len={len(text)})")
                filtered_indices.append(i)
                count += 1

                if max_examples is not None and count >= max_examples:
                    break

            self.dataset = self.dataset.select(filtered_indices)
            print(f"Dataset filtered to {len(self.dataset)} examples "
                  f"(max_len={max_text_length})")

        # Removed casting column to Audio to bypass dataset decoding issue
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        audio_data = item["audio"]
        if isinstance(audio_data, dict):
            import soundfile as sf
            import io
            if "bytes" in audio_data and audio_data["bytes"] is not None:
                audio_array, sr = sf.read(io.BytesIO(audio_data["bytes"]))
            elif "path" in audio_data and audio_data["path"] is not None:
                audio_array, sr = sf.read(audio_data["path"])
            elif "array" in audio_data:
                audio_array = audio_data["array"]
                sr = audio_data["sampling_rate"]
            else:
                raise ValueError(f"Missing audio content in dict: {audio_data.keys()}")
        else:
            raise ValueError(f"Unknown audio format: {type(audio_data)}")


        waveform = torch.tensor(audio_array, dtype=torch.float32)

        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)

        if sr != self.sample_rate:
            waveform = waveform.unsqueeze(0)
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
            waveform = waveform.squeeze(0)

        text = item.get("text", item.get("transcription",
                        item.get("sentence", "")))
        if text is None:
            text = ""
        text = text.upper()

        file_id = item.get("file", item.get("id", f"sample_{idx}"))

        encoded = self.tokenizer.encode(text)
        input_ids = torch.tensor(encoded.ids, dtype=torch.long)

        return {
            "file_id": str(file_id),
            "audio": waveform,
            "input_ids": input_ids,
            "text": text,
        }


class VoiceCollator:
    """Custom collator that pads audio and text to batch max lengths."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        audio_list = [item['audio'] for item in batch]
        input_ids_list = [item['input_ids'] for item in batch]
        texts = [item['text'] for item in batch]

        padded_audio = pad_sequence(audio_list, batch_first=True,
                                    padding_value=0.0)

        pad_id = self.tokenizer.token_to_id(config.PAD_TOKEN)
        if pad_id is None:
            pad_id = 0

        padded_input_ids = pad_sequence(input_ids_list, batch_first=True,
                                        padding_value=pad_id)

        return {
            "audio": padded_audio,
            "input_ids": padded_input_ids,
            "text": texts,
            "audio_lengths": torch.tensor([len(x) for x in audio_list],
                                          dtype=torch.long),
            "target_lengths": torch.tensor([len(x) for x in input_ids_list],
                                           dtype=torch.long),
        }


def get_dataloaders(batch_size=config.BATCH_SIZE,
                    num_workers=config.NUM_WORKERS, dataset_name=None):
    if dataset_name is None:
        dataset_name = getattr(config, 'HF_DATASET_NAME',
                               "m-aliabbas/idrak_timit_subsample1")
    tokenizer = get_tokenizer(save_path=config.TOKENIZER_PATH)

    max_examples = config.OVERFIT_NUM_EXAMPLES if config.OVERFIT_MODE else None
    max_text_length = (config.OVERFIT_MAX_TEXT_LENGTH
                       if config.OVERFIT_MODE else None)

    try:
        train_dataset = HuggingFaceSpeechDataset(
            dataset_name=dataset_name, tokenizer=tokenizer,
            sample_rate=config.SAMPLE_RATE, split="train",
            max_examples=max_examples, max_text_length=max_text_length)
        val_dataset = HuggingFaceSpeechDataset(
            dataset_name=dataset_name, tokenizer=tokenizer,
            sample_rate=config.SAMPLE_RATE, split="validation",
            max_examples=max_examples, max_text_length=max_text_length)
    except (ValueError, KeyError, Exception):
        try:
            full_dataset = HuggingFaceSpeechDataset(
                dataset_name=dataset_name, tokenizer=tokenizer,
                sample_rate=config.SAMPLE_RATE, split="train",
                max_examples=max_examples, max_text_length=max_text_length)
        except Exception:
            from datasets import load_dataset as hf_load_dataset
            ds = hf_load_dataset(dataset_name)
            if hasattr(ds, 'keys'):
                first_split = list(ds.keys())[0]
                full_dataset = HuggingFaceSpeechDataset(
                    dataset_name=dataset_name, tokenizer=tokenizer,
                    sample_rate=config.SAMPLE_RATE, split=first_split,
                    max_examples=max_examples, max_text_length=max_text_length)
            else:
                raise ValueError(f"Could not load dataset {dataset_name}")

        dataset_size = len(full_dataset)
        train_size = int(dataset_size * config.TRAIN_SPLIT)
        val_size = dataset_size - train_size
        train_dataset, val_dataset = random_split(
            full_dataset, [train_size, val_size])

    collator = VoiceCollator(tokenizer)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collator,
        pin_memory=config.PIN_MEMORY)

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collator,
        pin_memory=config.PIN_MEMORY)

    return train_loader, val_loader
