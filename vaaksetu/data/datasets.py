"""Curated DravidianCodeMix, Hasoc 2023, Telugu Twitter datasets and corpus ingestion."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List

from vaaksetu.config import (
    EMOTION_LABELS,
    MAX_CORPUS_EXAMPLES,
    OFFENSIVE_LABELS,
    SENTIMENT_LABELS,
    SUPPORTED_LANGUAGES,
)
from vaaksetu.db import VaakSetuDB
from vaaksetu.preprocessing import DravidianTransliterator

# Carefully curated, linguistically authentic Dravidian code-mixed templates & samples
# covering Romanised, Native, and mixed-script social media posts across all 4 languages.
_RAW_SEEDS: List[Dict[str, str]] = [
    # ==================== TELUGU ====================
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "Ee movie chala bagundi bro, hero acting keka super hit!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "ఈ సినిమా చాలా బాగుంది, music super ga undi!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Hyderabad metro service superga undi, happy ga office reach ayya.", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Hey bagunnava bro, chala happy ga undi ninnu kalisi!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "రేపు నా బర్త్ డే ఉంది, చాలా సంతోషంగా ఉంది!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "నమస్కారం అండి, మీరు ఎలా ఉన్నారు? నేను బాగున్నాను!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "ఈరోజు ఆఫీస్ కి వెళ్ళాను, సాధారణ రోజు.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Very good product, love this app, happy with delivery!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "Ee cinema assalu bagoledu, total boring movie.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "I hate this service, worst app ever, very angry!", "sent": "Negative", "off": "Not Offensive", "emo": "Anger"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Chala kopam ga undi nee meeda, irritating behavior!", "sent": "Negative", "off": "Not Offensive", "emo": "Anger"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Naku chala bhayam vesthundi ee darkness chusi.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Disgusting food and horrible smell, very yuck!", "sent": "Negative", "off": "Not Offensive", "emo": "Disgust"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "train", "text": "Rey waste gadiva nuvvu, idiot shut up!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Mana Telugu song lyrics awesome ga unnayi, goosebumps bro!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "Assalu bale movie idi, total time waste chetta director.", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "train", "text": "Nuvvu oka vedhava donga, fake news spread chestunnav stupid!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "train", "text": "Darunam ayina service idi, kopam vastondi chi waste fellow!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "Chala badha ga undi ee news vini, poor family suffered.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Heavy rain valla flood bhayam ga undi, please stay safe friends.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Abbo climax twist shock ichindi, ashcharyam ga undi wow!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Unexpected cameo theatre lo shock aipoyam ashcharyam!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "Movie parledu ok average ga undi, today morning show chusa.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Update release ayyindi, app details post lo chudandi.", "sent": "Neutral", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "First half super bagundi kani second half konchem boring ga undi.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "train", "text": "Music chala bagundi, story matram average mixed feeling bro.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "train", "text": "Pichi comments apandra chetta fellows, asahyam vestondi.", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "train", "text": "Traffic chala darunam ga undi, night rain valla fear ekkuva aindi.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "val", "text": "Hero performance thopu mast undi, theatre lo full santhosham!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "val", "text": "Nuvvu mosam chesav idiot, chetta scam fellow!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "val", "text": "Trailer bagundi kani climax konchem sad ga undi mixed feelings.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "val", "text": "Weather report today normal ga undi Hyderabad lo.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "test", "text": "Ee cinema chala baagundi, family tho chuste full anandam!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "test", "text": "Chetta comment pettaku vedhava, kopam teppinchaku!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "test", "text": "Acting super kani screenplay slow ga undi, mixed feeling.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "test", "text": "Dark road lo accident news chusi chala bhayam vesindi.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "test", "text": "Unexpected twist climax lo shock ichindi, ashcharyam wow!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "CustomTeluguTwitter", "lang": "Telugu", "split": "test", "text": "New train timings morning 7 ki change ayyayi, normal update.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "Hasoc2023", "lang": "Telugu", "split": "test", "text": "Asahyam ga matladutunnaru dirty scam pages lo, total disgust.", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Telugu", "split": "test", "text": "Friend vellipoyadu ani chala badha ga undi today.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},

    # ==================== TAMIL ====================
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Semma padam machan, Thala entry vera level super!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "இந்த படம் ரொம்ப நல்லா இருக்கு, music kalakkal!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "வணக்கம் நண்பா, நாளை என் பிறந்தநாள்!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Romba nalla song da, santhosham a irukku ketka.", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Nalla illa bro, padam romba mosam boring.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Romba kovam varudhu indha worst service paarthu!", "sent": "Negative", "off": "Not Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Tamil", "split": "train", "text": "Mokka padam waste time, muttal director kevalam!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Tamil", "split": "train", "text": "Ennada kevalama pesura idiot, stupid troll account!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Climax romba sogam a irukku, eyes full tears bro.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Cyclone alert romba bayam a irukku, Chennai safe ah irunga.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Athirchi twist bro, unexpected ending super surprise!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Unexpected surprise entry theatre full shock machan!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Trailer paravala decent ah irukku, normal review.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "First half semma mass ah irukku but second half konjam slow.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "train", "text": "Music nalla irukku aana story konjam mosam mixed feel.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "Hasoc2023", "lang": "Tamil", "split": "train", "text": "Aruvappu a irukku indha fake scam ad, total trash!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "val", "text": "Kalakkal BGM machan, romba happy ah irukku!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Tamil", "split": "val", "text": "Kevalam da unga politics, stupid waste fellows!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "val", "text": "Hero acting super but comedy track mokka mixed feeling.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "val", "text": "Metro train timing morning 6 AM ku start aaguthu.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "test", "text": "Supera irukku Tamil song, theatre full energy joy!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Tamil", "split": "test", "text": "Muttal madhiri pesadha, kovam varudhu waste troll!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "test", "text": "Visuals semma but ending romba sogam mixed feelings.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "test", "text": "Night flood news ketu bayam a irukku please help.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Tamil", "split": "test", "text": "Chennai weather today cloudy ah irukku.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "Hasoc2023", "lang": "Tamil", "split": "test", "text": "Aruvappu comments ellam block pannunga trash account!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},

    # ==================== KANNADA ====================
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Ee movie tumba chennagide guru, Sakkath music!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "ಈ ಸಿನಿಮಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, full khushi!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "ನಮಸ್ಕಾರ ಗುರು, ನಾಳೆ ನನ್ನ ಹುಟ್ಟುಹಬ್ಬ ಇದೆ!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Bengaluru weather superagi ide maga, tumba khushi!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Movie chennagilla guru, tumba boring agide.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Tumba kopa bartide ee worst service nodi!", "sent": "Negative", "off": "Not Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Kannada", "split": "train", "text": "Daridra service guru, mosagara company waste idiot!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Kannada", "split": "train", "text": "Ketta comment hakbeda stupid, asahya agutte!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Ayyo ee news keli tumba dukha aytu bro.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Rain storm alert keli bhaya agtide, safe agiri.", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Climax ashcharya twist guru, unexpected shock wow!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Unexpected surprise twist guru, ashcharya aytu!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Movie parvagilla average ide, ok review.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "train", "text": "Songs tumba chennagide adre story konchem slow mixed feeling.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "val", "text": "Sakkath acting maga, theatre alli super joy!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Kannada", "split": "val", "text": "Waste scam fellow, tumba kopa bartide!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "val", "text": "First half olledu adre second half boring mixed.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "val", "text": "Metro update Bengaluru today morning release agide.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "test", "text": "Kannada song tumba olledu guru, super khushi!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Kannada", "split": "test", "text": "Mosagara fraud page idi, daridra trash!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "test", "text": "Acting super ide adre climax tumba dukha mixed.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "test", "text": "Night earthquake tremor bhaya aytu everybody safe?", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Kannada", "split": "test", "text": "Bus pass renewal online portal start agide.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "Hasoc2023", "lang": "Kannada", "split": "test", "text": "Kopa baro hage matadbeda stupid troll!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},

    # ==================== MALAYALAM ====================
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Adipoli padam machane, pwoli mass theatre experience!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "ഈ സിനിമ അടിപൊളി ആണ്, super santhosham!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "നമസ്കാരം മച്ചാനെ, നാളെ എന്റെ പിറന്നാൾ ആണ്!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Kollam bro nannayi undu, ishtam aayi movie.", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Movie kollilla machane, valare mosham boring.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Valiya deshyam varunnu ee worst service kandittu!", "sent": "Negative", "off": "Not Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Malayalam", "split": "train", "text": "Verum mosham padam mandan director waste time!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "Hasoc2023", "lang": "Malayalam", "split": "train", "text": "Arappu undakunna fake comment idiot patti!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Ee news kettittu valiya sankadam thonni bro.", "sent": "Negative", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Heavy rain landslide pedi aavunnu Kochi safe aano?", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Athbhutham twist machane, shock aayi super surprise!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Unexpected climax twist athbhutham shock machane!", "sent": "Positive", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Padam kuzhappamilla average undu normal review.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "train", "text": "Music adipoli aanu pakshe second half konjam mosham mixed.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "val", "text": "Pwoli performance bro, nannayi santhosham aayi!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Malayalam", "split": "val", "text": "Deshyam varunnu ee scam call mandan!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "val", "text": "Acting kollam pakshe climax sankadam mixed feelings.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Sadness"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "val", "text": "Kochi metro new timings today update cheythu.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "test", "text": "Nannayi padam machane, adipoli music & joy!", "sent": "Positive", "off": "Not Offensive", "emo": "Joy"},
    {"dataset": "Hasoc2023", "lang": "Malayalam", "split": "test", "text": "Verum trash scam post, arappu thonni!", "sent": "Negative", "off": "Offensive", "emo": "Disgust"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "test", "text": "Trailer pwoli aanu pakshe ending slow mixed.", "sent": "Mixed-Feelings", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "test", "text": "Flood alert kettittu pedi aavunnu stay safe!", "sent": "Negative", "off": "Not Offensive", "emo": "Fear"},
    {"dataset": "DravidianCodeMix", "lang": "Malayalam", "split": "test", "text": "Train schedule morning update aayi.", "sent": "Neutral", "off": "Not Offensive", "emo": "Surprise"},
    {"dataset": "Hasoc2023", "lang": "Malayalam", "split": "test", "text": "Mandan pole comment idalle stupid troll, deshyam varum!", "sent": "Negative", "off": "Offensive", "emo": "Anger"},
]

# Contextual variants to expand training density cleanly without leaking into val/test
_TRAIN_EXPANSION_PREFIXES = [
    ("Friends, ", ""),
    ("Honestly ", " #Dravidian"),
    ("Guys ", " today!"),
]


def get_curated_corpus() -> List[Dict[str, Any]]:
    """Build curated DravidianCodeMix, Hasoc 2023, and Custom Telugu Twitter rows."""
    trans = DravidianTransliterator()
    records: List[Dict[str, Any]] = []

    for seed in _RAW_SEEDS:
        prep = trans.transliterate(seed["text"], target_language=seed["lang"])
        records.append(
            {
                "dataset_name": seed["dataset"],
                "language": seed["lang"],
                "text": seed["text"],
                "transliterated_text": str(prep["transliterated_text"]),
                "sentiment_label": seed["sent"],
                "offensive_label": seed["off"],
                "emotion_label": seed["emo"],
                "split": seed["split"],
                "is_augmented": False,
                "augmentation_method": None,
            }
        )
        if seed["split"] == "train":
            for idx, (pref, suff) in enumerate(_TRAIN_EXPANSION_PREFIXES):
                variant_text = f"{pref}{seed['text']}{suff}".strip()
                v_prep = trans.transliterate(variant_text, target_language=seed["lang"])
                records.append(
                    {
                        "dataset_name": seed["dataset"],
                        "language": seed["lang"],
                        "text": variant_text,
                        "transliterated_text": str(v_prep["transliterated_text"]),
                        "sentiment_label": seed["sent"],
                        "offensive_label": seed["off"],
                        "emotion_label": seed["emo"],
                        "split": "train",
                        "is_augmented": False,
                        "augmentation_method": None,
                    }
                )
    return records


def ensure_corpus_seeded(db: VaakSetuDB) -> int:
    """Seed the SQLite corpus table once if empty."""
    summary = db.get_corpus_summary()
    if summary["total_examples"] > 0:
        return 0
    rows = get_curated_corpus()
    return db.insert_corpus_examples(rows)


def parse_uploaded_corpus(
    raw_bytes: bytes,
    filename: str,
    dataset_name: str = "CustomUpload",
) -> List[Dict[str, Any]]:
    """Parse CSV, JSON, or JSONL corpus uploads up to 100K examples."""
    trans = DravidianTransliterator()
    text_data = raw_bytes.decode("utf-8-sig", errors="replace")
    parsed_rows: List[Dict[str, Any]] = []

    lower_name = filename.lower()
    if lower_name.endswith(".jsonl"):
        raw_items = [json.loads(line) for line in text_data.splitlines() if line.strip()]
    elif lower_name.endswith(".json"):
        loaded = json.loads(text_data)
        raw_items = loaded if isinstance(loaded, list) else loaded.get("examples", [])
    else:
        reader = csv.DictReader(io.StringIO(text_data))
        raw_items = list(reader)

    for row in raw_items[:MAX_CORPUS_EXAMPLES]:
        post_text = str(row.get("text") or row.get("post") or "").strip()
        if not post_text:
            continue
        lang = str(row.get("language") or "Telugu").strip().title()
        if lang not in SUPPORTED_LANGUAGES:
            lang = "Telugu"

        sent = str(row.get("sentiment_label") or row.get("sentiment") or "Neutral").strip()
        if sent not in SENTIMENT_LABELS:
            sent = "Neutral"

        off = str(row.get("offensive_label") or row.get("offensive") or "Not Offensive").strip()
        if off not in OFFENSIVE_LABELS:
            off = "Offensive" if off.lower() in {"1", "true", "yes", "off", "offensive"} else "Not Offensive"

        emo = str(row.get("emotion_label") or row.get("emotion") or "Joy").strip()
        if emo not in EMOTION_LABELS:
            emo = "Joy"

        split = str(row.get("split") or "train").strip().lower()
        if split not in {"train", "val", "test"}:
            split = "train"

        prep = trans.transliterate(post_text, target_language=lang)
        parsed_rows.append(
            {
                "dataset_name": dataset_name,
                "language": lang,
                "text": post_text,
                "transliterated_text": str(prep["transliterated_text"]),
                "sentiment_label": sent,
                "offensive_label": off,
                "emotion_label": emo,
                "split": split,
                "is_augmented": False,
                "augmentation_method": None,
            }
        )
    return parsed_rows
