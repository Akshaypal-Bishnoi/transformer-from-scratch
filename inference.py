import torch
from config import get_config, latest_weights_file_path
from train import get_model
from dataset import causal_mask
from tokenizers import Tokenizer

def translate(sentence: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = get_config()

    # Load tokenizers
    tokenizer_src = Tokenizer.from_file(config["tokenizer_file"].format(config["lang_src"]))
    tokenizer_tgt = Tokenizer.from_file(config["tokenizer_file"].format(config["lang_tgt"]))

    # Load model
    model = get_model(
        config,
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size()
    ).to(device)

    model_path = latest_weights_file_path(config)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # Encode source
    src_ids = tokenizer_src.encode(sentence).ids
    src_ids = src_ids[: config["seq_len"] - 2]

    sos = tokenizer_tgt.token_to_id("[SOS]")
    eos = tokenizer_tgt.token_to_id("[EOS]")
    pad = tokenizer_tgt.token_to_id("[PAD]")

    encoder_input = torch.tensor(
        [sos] + src_ids + [eos] + [pad] * (config["seq_len"] - len(src_ids) - 2),
        dtype=torch.long
    ).unsqueeze(0).to(device)

    encoder_mask = (encoder_input != pad).unsqueeze(1).unsqueeze(1)

    with torch.no_grad():
        encoder_output = model.encode(encoder_input, encoder_mask)

        decoder_input = torch.tensor([[sos]], device=device)

        for _ in range(config["seq_len"]):
            decoder_mask = causal_mask(decoder_input.size(1)).to(device)
            out = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            probs = model.project(out[:, -1])
            next_token = probs.argmax(dim=-1)

            decoder_input = torch.cat([decoder_input, next_token.unsqueeze(0)], dim=1)

            if next_token.item() == eos:
                break

    return tokenizer_tgt.decode(decoder_input.squeeze(0).tolist())
