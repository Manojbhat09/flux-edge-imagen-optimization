import json
import os
import torch
from PIL import Image
from diffusers import DiffusionPipeline, AutoencoderTiny
from transformers import AutoTokenizer, T5EncoderModel
import gc
from tqdm import tqdm
# Set up the pipeline
Pipeline = None
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

ckpt_id = "black-forest-labs/FLUX.1-schnell"
ckpt_revision = "741f7c3ce8b383c54771c7003378a50191e9efe9"

def empty_cache():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()

empty_cache()
dtype, device = torch.bfloat16, "cpu"
generator = torch.Generator(device=device)

torch.backends.cudnn.deterministic = False
# vae = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=dtype)
# quantize_(vae, int8_weight_only())
text_encoder_2 = T5EncoderModel.from_pretrained(
        "city96/t5-v1_1-xxl-encoder-bf16", torch_dtype=dtype
    )
pipeline = DiffusionPipeline.from_pretrained(
    ckpt_id,
    # vae=vae, 
    text_encoder_2=text_encoder_2, 
    revision=ckpt_revision,
    torch_dtype=dtype,
)#.to(device)

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(0.99)
pipeline.text_encoder.to(memory_format=torch.channels_last)
pipeline.transformer.to(memory_format=torch.channels_last)
pipeline.vae.to(memory_format=torch.channels_last)
pipeline.vae = torch.compile(pipeline.vae)
pipeline._exclude_from_cpu_offload = ["vae"]
pipeline.enable_sequential_cpu_offload()

# Load the prompts
text = '''[
  {"prompt": "glycolysis, phosphofructokinase, ATP synthase, citric acid cycle, oxidative phosphorylation", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "mellifluous, ephemeral, luminescent, crepuscular, callipygian", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "neuroplasticity, angiogenesis, osteoporosis, thrombosis, immunosuppression", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "geomorphology, paleoecology, stratigraphy, fossilization, plate tectonics", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "pharmacokinetics, toxicology, biochemistry, chromatography, spectroscopy", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "existentialism, phenomenology, cognitive bias, emotional intelligence, social constructivism", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "archaeology, anthropology, historiography, cultural relativism, ethnomusicology", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "paradox, dichotomy, synergy, entropy, singularity", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "thixotropy, velleity, abstruse, perspicacious, ultracrepidarian", "negative_prompt": null, "width": null, "height": null, "seed": null},
  {"prompt": "posteroexternal, eurythmical, inspection, semicotton, specification, Mercatorial, ethylate, misprint", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "pancyclopedic, iatrological, cognizant, reactology, howlet, arabin, refly, Aquilian", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "unscorned, relast, infraclavicle, Kaldani, unpocket, punter, ytterbium, overflourish", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "Ipomoea, angiopressure, antidomestic, turnpiker, Meleagris, marquee, Eleazar, acrophonetic", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "dufferdom, unzealousness, handkerchiefful, utfangethef, lymphocytotic, Lottie, stilter, unpunishable", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "stasimetric, predistributor, postolivary, Saura, hypobranchial, gadolinia, Gotham, savin", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "nonrhythmic, underseam, anticolic, prostrative, jeoparder, saxifragaceous, blacker, unsteady", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "Hapalidae, amarthritis, talkful, novelish, slite, towhead, autolater", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "efface, intraleukocytic, angularness, hexabiose, millsite, koali, reincorporation, legit", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "monolinguist, orbitale, orthodontia, yea, zopilote, thatchy, cobbler, tending", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "achilleine, maidhood, legatee, misarchism, spatterproof, stella, doli, extrapelvic", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "tabla, vomiture, cycler, argenteum, stockcar, amphitropous, Timon, terebinthinate", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "subtilist, Albert, preominate, magiristic, unhustling, membranocalcareous, crissal, horreum", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "rebudget, graziery, hammerwort, chondrosarcoma, didascaliae, uncircumlocutory, miliolite, honorability", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "pickery, cuticolor, defluous, orometry, inconsistent, quaestorian", "negative_prompt": null, "width": null, "height": null, "seed": 1103539857},
  {"prompt": "coactor, haustral, menisciform, Elamite, bemaim, pharyngorhinoscopy, pseudocarp, quadrijugal", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "examinationist, tymp, pseudofluctuation, oidioid, taplet, unreworded, evangelicalism, omphalopsychite", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "definition", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "scur", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "nitrocotton, spoliarium, dracontian, beakerman, pulverulent, Trichostrongylus, amygdalopathy, shoehorn", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "semispiritous, apathogenic, backachy, linguodistal, puzzlingness, Antheia, Parasitidae, Dorothy", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "discomfortableness, trabal, fishweir, panspermia, raukle, acatholic", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "thrummers, Chrysotis, girdle, jollify, sublingua, hydriform, tetrastoon, monovoltine", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "sensoriglandular, urchiness, unprayed, Atfalati, amylodextrin, quinaldinic, oddman, ectepicondylar", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "thermacogenesis, flob, boatkeeper, Styrian, semicivilization, crutchlike, unestablishment, rehabilitation", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "overbumptious, Trematoda, mediumship, backrope, immurement, stimulatress, Cathay, Raphaelism", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "paleobotanical, pancratic, sond, tilde, spinogalvanization, cuneate, transpeninsular, hemometry", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "tubiporid, malinfluence, zeunerite, recelebration, pleuriseptate, adject, inflectedness, mistyish", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "porencephalous, immersive, Bengali, stylizer, suspectable", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "oversock, genocidal, bonetail, neurobiotactic, untiring, bonspiel, patronizable, augurous", "negative_prompt": null, "width": null, "height": null, "seed": 2859954193},
  {"prompt": "Koiari, phenanthroline, unlittered, arthrotome, acton, steroid, Glathsheimr, fady", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "Podozamites, malarioid, gurrah, kiloparsec, metrosynizesis, heptanoic, unmist, pearler", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "nonhero, masculist, phalangidan, volutoid, irreproachableness, crenelation, cliency, cultivation", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "postzygapophysial, Erythrina, triboluminescent, Arbela, biography, glandulose, unfrugalness, stenocrotaphia", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "tetragonus, tridecylene, syncranterian, slapdashery, dredger, enneapetalous, beg, bacteritic", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "gammoner, joaquinite, stony, symbranchiate, epiphysitis, Smilaceae, Gallophile, Herakles", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "cokernut, dampang, gutturopalatal, escalator, unregeneration, osteocele, chionablepsia, Philistinely", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "autobiology, Sarcoptes, postless, unfeoffed, merestone, helioscopy, plotty, reflectance", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "cephalopod, peneplain, colorize, Gelechia, platane, dividual, uppard, feif", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "Onagra, pelvisternum, dishful, Vannic, sulfaminic, behead, interruptory, stachyose", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "demonstrate, octopetalous, dirndl, neoparaffin, Mermnad, Londonish, pretreaty, theatrophonic", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "platinum, neutralist, donate, myristicaceous, brawn, clerkship, papish, prenephritic", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "impayable, Codrus, amba, nontransgression, hartite, malicorium, actualness, horseweed", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "pyosalpinx, underswain, adiaphorist, farseeingness, Mitchell, vulgarism, spitbox, profluvium", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "unburstableness, dorsalward, thyroxine, graffage, octoid, Kazak, announcement, cafiz", "negative_prompt": null, "width": null, "height": null, "seed": 1724474973},
  {"prompt": "septuplet, perisinuous, vertebral, copular", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "appointe", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "urethralgia", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "fruitade, Cahenslyism, brattish, sauty, twistless, splitfruit, auriculate, cerographist", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "regality, capstone, larnax, precious, navelwort", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "imprisonable, forechamber, demagogic, monotropic, blandiloquious, blechnoid, uncarnivorous, exacter", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "satiety, acuity, unwitherable, Pygmy, ramlike, Curtis, fingerstone, rewhisper", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "nepote, frisure, synonymics, amnionate, dilogy, discussional, phantasmagorical, unifloral", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "forerunner, Caeciliidae, cuprite, flacourtiaceous, tammie, petrosquamous, bridale, rorifluent", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "trituberculism, refuser, confederationist, bronzite, questor, Randite, cryptogamic, moonrise", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "interconvertible, undominated, gonosomal, brassish, procural", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "vagrant, pretransportation, unabsolute, denat, underbasal, marvelous, vicecomital, Ada", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "trinality, Bolag, cryogenics, bemuffle, avadana, keratoid, faints, Lophortyx", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "counterdiscipline, sassy, precomposition, ragamuffin, sphygmogram, temporocerebellar, Canopic, Bikram", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "ketchup, periostracal, postrostral, palmo, Nuba, analogue, squillid, Sinaean", "negative_prompt": null, "width": null, "height": null, "seed": 1993548062},
  {"prompt": "confiscatable", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "untenibleness, gynecocracy, overcapitalization, demiplate, shockable", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "Amish, determinateness", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "quietude, screwball, compilatory, Athyrium, corradial, thinghood, puttyroot, preclaim", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "prelithic, upchuck, sibylla, meta, subantichrist, ambarella, hotness, adactylism", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "aquapuncture", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "Anthribidae, Baluchistan, Lepidotus, dynamitard", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "valvulotomy, fissiparous, postorgastic, spinaceous, ureterocervical, acraldehyde, schemata, enmuffle", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "propraetorian, onflow, mynpachtbrief, dyslalia, Negrophobe, rhinocerotoid, Alebion, Waiilatpuan", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "polyfoil, geogonic, antepileptic, repatency, preremote, feuilletonism, supertranscendent, simious", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "chiromantic, braconid, spinae, entomological, sarcoenchondroma, truthteller, hornlike, Ficoideae", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "praam, miscellanea, footrope, turquoiseberry", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "tonetics, scleratogenous, traducer, uranometry, impecuniary, midnight, saccular, otoconite", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "metestick, stupend, policeman, kinesiological, bousy, Leucippus, bejezebel, lupulinum", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322},
  {"prompt": "doctorfish, uncrucified, halogenous, pectinite, isoteles, pyraloid, mastochondrosis, simball", "negative_prompt": null, "width": null, "height": null, "seed": 1228303322}
]'''

prompts = json.loads(text)

# Create the dataset directory
dataset_dir = 'dataset'
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

print("total size of the dataset: ", len(prompts))
# Generate the images
for i, prompt in tqdm(enumerate(prompts)):
    image = pipeline(prompt=prompt['prompt'], width=1024, height=1024, guidance_scale=0.0, num_inference_steps=4, max_sequence_length=256, output_type="pil").images[0]
    image.save(os.path.join(dataset_dir, f'{i}.jpg'))
    
    # Create the corresponding text file
    with open(os.path.join(dataset_dir, f'{i}.txt'), 'w') as f:
        f.write(prompt['prompt'])

# Generate regularization images
regularization_prompts = [
    "A beautiful landscape with a mountain and a lake",
    "A cityscape with tall buildings and busy streets",
    "A portrait of a person with a smile and a hat",
    "A still life with fruit and a vase",
    "A fantasy creature with wings and a tail",
]

for i, prompt in tqdm(enumerate(regularization_prompts)):
    image = pipeline(prompt=prompt, width=1024, height=1024, guidance_scale=0.0, num_inference_steps=4, max_sequence_length=256, output_type="pil").images[0]
    image.save(os.path.join(dataset_dir, f'{len(prompts) + i}.jpg'))
    
    # Create the corresponding text file
    with open(os.path.join(dataset_dir, f'{len(prompts) + i}.txt'), 'w') as f:
        f.write(prompt)

print("Dataset generated successfully!")
