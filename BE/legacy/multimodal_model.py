import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
from mediscan.models.classifier import MIMICModel


class MedicalReportGenerator(nn.Module):
    def __init__(self, encoder_weights_path='baseline_weights.pth'):
        super(MedicalReportGenerator, self).__init__()

        print("Initializing visual module (DenseNet121)...")
        self.encoder = MIMICModel(num_classes=14, pretrained=False)

        try:
            self.encoder.load_state_dict(torch.load(encoder_weights_path, map_location='cpu', weights_only=True))
            print(f"✅ Successfully loaded vision weights from {encoder_weights_path}")
        except Exception as e:
            print(f"⚠️ Weights {encoder_weights_path} not found. Using base weights.")

        self.encoder.model.classifier = nn.Identity()
        encoder_out_features = 1024

        print("Initializing language module (DistilGPT-2)...")
        config = GPT2Config.from_pretrained('distilgpt2', add_cross_attention=True)
        self.decoder = GPT2LMHeadModel.from_pretrained('distilgpt2', config=config)

        self.tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token

        decoder_hidden_size = config.n_embd

        self.projection = nn.Linear(encoder_out_features, decoder_hidden_size)

    def forward(self, images, input_ids, attention_mask):
        visual_features = self.encoder(images)
        visual_features = visual_features.unsqueeze(1)
        projected_features = self.projection(visual_features)
        outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=projected_features,
            labels=input_ids
        )

        return outputs.loss


if __name__ == "__main__":
    print("\n--- TESTING MULTIMODAL PIPELINE ---")
    model = MedicalReportGenerator()

    dummy_image = torch.randn(1, 3, 224, 224)
    sample_text = "The heart size is normal. No pneumonia."
    tokens = model.tokenizer(sample_text, return_tensors="pt")

    print("\nRunning image and text through the network...")
    loss = model(dummy_image, tokens['input_ids'], tokens['attention_mask'])

    print(f"\n✅ SUCCESS! Network connected. Current generation loss: {loss.item():.4f}")
    print("Architecture ready for training on our multimodal dataset!")
