import traceback
import streamlit as st
#from fastai.vision.all import *

st.title("Chanel, Chloé ou Gucci ?")

try:
    import torch, pickle
    from fastai.vision.all import *
    torch.load('export.pkl', map_location='cpu', pickle_module=pickle, weights_only=False)
    st.success("torch.load worked")
except BaseException:
    st.code(traceback.format_exc())
    st.stop()

@st.cache_resource
def load():
    return load_learner('export.pkl')

learn = load()
file = st.file_uploader("Send a bag picture", type=["jpg", "jpeg", "png"])
if file:
    img = PILImage.create(file)
    st.image(img.to_thumb(300, 300))
    pred, idx, probs = learn.predict(img)
    st.write(f"**{pred}** ({probs[idx]:.0%})")
    st.bar_chart({str(l): float(p) for l, p in zip(learn.dls.vocab, probs)})