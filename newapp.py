import streamlit as st
from PIL import Image
from tensorflow import keras
from tensorflow.keras.utils import load_img,img_to_array
import numpy as np
from keras.models import load_model


#model = load_model('./Model/BC.h5',compile=False)
model = load_model('BC.h5',compile=False)
lab = {0: 'Bangda', 1: 'Bombay Duck', 2: 'Catfish', 3: 'Garra Rufa', 4: 'Hilsa', 5: 'Jhinga', 6: 'Katla', 7: 'Khekda', 8: 'Pomfret', 9: 'Rani', 10: 'Rawas', 11: 'Rohu', 12: 'Sumrai', 13: 'Tilapia'}

def processed_img(img_path):
    img=load_img(img_path,target_size=(224,224,3))
    img=img_to_array(img)
    img=img/255
    img=np.expand_dims(img,[0])
    answer=model.predict(img)
    y_class = answer.argmax(axis=-1)
    print(y_class)
    y = " ".join(str(x) for x in y_class)
    y = int(y)
    res = lab[y]
    print(res)
    return res


import base64
def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"gif"};base64,{encoded_string.decode()});
        background-size: cover
    }}
    </style>
    """,
    unsafe_allow_html=True
    )
add_bg_from_local('ocean.gif')   

def run():
    img_logo = Image.open('aquaai.jpg')
    st.image(img_logo, use_column_width=False)
    st.write("")
    st.markdown('''<h1 style='text-align: center; font-family:Gabriola; color: Black;'>🐬🐟Aqua-AI🐬🐟</h1>''',
                unsafe_allow_html=True)

    img_file = st.file_uploader("Choose an Image of Fish", type=["jpg", "png"])
    if img_file is not None:
        st.image(img_file,use_column_width=False)
        save_image_path = './upload_images/'+img_file.name
        with open(save_image_path, "wb") as f:
            f.write(img_file.getbuffer())

        if st.button("Predict"):
            result = processed_img(save_image_path)
            #st.success("Predicted Fish is: "+result)
            st.markdown(f"<h3 style='color: green;font-family: Gabriola;'>Predicted Fish is: {result}</h3>", unsafe_allow_html=True)
run()
