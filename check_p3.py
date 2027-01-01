"""فحص سريع لشغل الشخص 3 (ما بيعمل تدريب كامل):  python check_p3.py"""
import tempfile
from pathlib import Path

import torch

from bilstm import BiLSTMDiacritizer
from data import ArabicText, DataPipeline
from ensemble import Ensemble, load_model
from official_metric import evaluate
from train import Predictor, collate
from transformer import DiacriticTransformer

torch.manual_seed(0)
pipeline = DataPipeline()
encoder = pipeline.encoder
val = pipeline.texts("val")

# 1) المقياس: مثال منعرف جوابه (غلط بآخر حرف من 3)
result = evaluate(["كَتَبَ"], ["كَتَبُ"])
assert round(result["total_der"], 2) == 33.33 and result["morph_der"] == 0
assert evaluate(val, val)["total_der"] == 0
print("1) metric OK")

# 2) الـ Transformer لازم يقدر يحفظ 8 عينات
model = DiacriticTransformer(encoder.num_chars, encoder.num_labels, 64, layers=2, dropout=0.0)
ids, labels, lengths = collate(pipeline.samples(val[:8]))
assert model(ids, lengths).shape == (*ids.shape, encoder.num_labels)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(301):
    loss = torch.nn.functional.cross_entropy(model(ids, lengths).flatten(0, 1), labels.flatten(),
                                             ignore_index=encoder.IGNORE)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"   step {step}: loss {loss.item():.3f}")
assert loss.item() < 0.2, "الموديل ما عم يتعلم"
print("2) transformer OK")

# 3) حفظ الموديل وتحميله لازم يعطي نفس النتيجة
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "test.pt"
    settings = {"arch": "transformer", "embed_dim": 64, "layers": 2, "dropout": 0.0}
    torch.save({"model": model.state_dict(), "args": settings}, path)
    loaded = load_model(str(path), encoder, "cpu")
model.eval()
with torch.no_grad():
    assert torch.allclose(model(ids), loaded(ids))
print("3) save/load OK")

# 4) الدمج مع الـ BiLSTM على جملة طويلة بتتقطع
bilstm = BiLSTMDiacritizer(encoder.num_chars, encoder.num_labels, 32, 32, 1, 0.0)
mix = Ensemble([model, bilstm], [1, 2]).eval()
with torch.no_grad():
    assert torch.allclose(mix(ids, lengths).sum(-1), torch.ones(ids.shape))
text = ArabicText.strip(" ".join(val[:5]))
assert ArabicText.strip(Predictor(mix, pipeline, "cpu").predict([text])[0]) == text
print("4) ensemble OK\nكلشي تمام")
