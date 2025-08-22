dtype, device = torch.bfloat16, "cuda"
    generator = torch.Generator(device=device)

    text_encoder_2 = T5EncoderModel.from_pretrained(
        "city96/t5-v1_1-xxl-encoder-bf16", revision = "1b9c856aadb864af93c1dcdc226c2774fa67bc86", torch_dtype=torch.bfloat16
    ).to(memory_format=torch.channels_last)
    
    vae = AutoencoderTiny.from_pretrained("RobertML/FLUX.1-schnell-vae_e3m2", revision="da0d2cd7815792fb40d084dbd8ed32b63f153d8d", torch_dtype=dtype)
    
    # path = os.path.join(HF_HUB_CACHE, "models--RobertML--FLUX.1-schnell-int8wo/snapshots/307e0777d92df966a3c0f99f31a6ee8957a9857a")
    # transformer_model = FluxTransformer2DModel.from_pretrained(path, torch_dtype=dtype, use_safetensors=False, generator= generator).to(memory_format=torch.channels_last)

    model_path = os.path.join(HF_HUB_CACHE, "models--zhangyang-0123--EcoDiffPrunedModels/snapshots/794cef6d3b7751442725fee909e1f75257c4b654/model/flux/flux.pkl")
    transformer_model = torch.load(model_path, map_location='cpu')
    quantize_(transformer_model, int8_weight_only())
    transformer_model = transformer_model.to(dtype=dtype).to(memory_format=torch.channels_last)
    

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    pipeline = DiffusionPipeline.from_pretrained(
        ckpt_id,
        vae=vae,
        revision=ckpt_revision,
        transformer=transformer_model,
        text_encoder_2=text_encoder_2,
        torch_dtype=dtype,
        ).to(device)

    from huggingface_hub import Repository
    # Define your Hugging Face username and repository name
    username = "manbeast3b"
    repo_name = "FLUX.1-schnell-transformer-sparse"

    # Create a directory to save the model
    model_dir = "flux_transformer_2d_model"
    import os
    os.makedirs(model_dir, exist_ok=True)
    
    # Save the model to the directory
    transformer_model.save_pretrained(model_dir)

    # Create a repository instance
    repo = Repository(
        local_dir=model_dir,
        repo_id=f"{username}/{repo_name}",
        repo_type="model",
    )
    
    # Push the model to the Hugging Face hub
    repo.push_to_hub(commit_message="Initial commit")
