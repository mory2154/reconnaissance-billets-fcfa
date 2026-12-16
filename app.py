import gradio as gr
from predire import predire   # on réutilise exactement la même fonction que predire.py


def analyser(image):
    """Appelée par la page web : vérifie qu'il y a bien une photo avant de prédire."""
    if image is None:
        return "Aucune photo : envoyez ou prenez une photo du billet.", None
    return predire(image)


page = gr.Interface(
    fn=analyser,
    inputs=gr.Image(type="pil", sources=["upload", "webcam"], label="Photo du billet"),
    outputs=[gr.Textbox(label="Réponse"),
             gr.Label(num_top_classes=5, label="Probabilités par billet")],
    title="Reconnaissance de billets FCFA",
    description="Prenez un billet BCEAO en photo (500, 1 000, 2 000, 5 000 ou 10 000 F). "
                "Si le modèle n'est pas sûr à au moins 70 %, il demande de reprendre la photo.",
    flagging_mode="never",
)

if __name__ == "__main__":
    page.launch()
