import gradio as gr

def on_tile_toggle(evt: gr.SelectData, images, selected_indices):
    idx = evt.index

    # toggle idx in selected_indices
    selected = set(selected_indices or [])
    if idx in selected:
        selected.remove(idx)
    else:
        selected.add(idx)
    selected = sorted(list(selected))

    # build gallery items with captions
    captions = ["✅ Selected" if i in selected else "" for i in range(len(images))]
    gallery_value = [[img, cap] for img, cap in zip(images, captions)]

    # return new gallery value + updated selected list
    return gallery_value, selected

def on_next(selected_indices, images):
    chosen = [images[i] for i in (selected_indices or [])]
    return f"Selected indices: {selected_indices}\nSelected images:\n" + "\n".join(chosen)

with gr.Blocks() as demo:
    images = [
        "https://picsum.photos/seed/1/200",
        "https://picsum.photos/seed/2/200",
        "https://picsum.photos/seed/3/200",
        "https://picsum.photos/seed/4/200",
        "https://picsum.photos/seed/5/200",
        "https://picsum.photos/seed/6/200",
    ]

    images_state = gr.State(images)
    selected_state = gr.State([])

    facet_gallery = gr.Gallery(
        label="Click to (un)select multiple images, then click Next",
        columns=6,
        height="auto",
        allow_preview=False,
        value=[[img, ""] for img in images],  # (image, caption)
    )

    # Each click toggles selection + updates captions
    facet_gallery.select(
        fn=on_tile_toggle,
        inputs=[images_state, selected_state],
        outputs=[facet_gallery, selected_state],
    )

    next_btn = gr.Button("Next")
    out = gr.Textbox(label="Debug", lines=6)

    next_btn.click(
        fn=on_next,
        inputs=[selected_state, images_state],
        outputs=out,
    )

demo.launch(server_name="192.168.100.141")
