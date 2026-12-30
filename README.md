# BDG(Distractor Generation)
Code for "A BERT-based Distractor Generation Scheme with Multi-tasking and Negative Answer Training Strategies."  
[Paper](https://www.aclweb.org/anthology/2020.findings-emnlp.393/)

[Dependencies](requirement.txt) · [Preprocessing](data_preprocessing) · [Selection notebook](BDG_selection.ipynb)

## Try one question offline

From the repository root, use Python 3.8+ without installing the training stack.

```bash
cd data_preprocessing
python convert_data.py --plain --input example.jsonl
python convert_data_bart.py --plain --input example.jsonl
python dataset_stat.py
```

Edit [example.jsonl](data_preprocessing/example.jsonl) to try your own multiple-choice question.
Each UTF-8 line has an article, a question, a list of choices and the correct letter (A is first).

```json
{"article":"Lin planted basil on the balcony.","question":"What did Lin plant?","options":["mint","basil","thyme","sage"],"answer":"B"}
```

Open `processed_data/example_cqa_dsep_a.csv`. It has three headerless rows, one per
incorrect choice. The first has the source, training target and correct answer.

```csv
Lin planted basil on the balcony. [SEP] What did Lin plant? [SEP] basil,mint,basil
```

| File ending | Second column | Third column |
| --- | --- | --- |
| `_dsep_a.csv` | One distractor per row | Correct answer |
| `_dsep.csv` | One distractor per row | Omitted |
| `_dall_a.csv` | All distinct distractors in order | Correct answer |
| `_dall.csv` | All distinct distractors in order | Omitted |

BART adds `_bart` before `.csv` and uses `</s>` between source fields and `///` between targets.
BERT uses `[SEP]` for both. Use a CSV reader for quotes, line breaks and commas.
These files contain the alternatives you supplied. The number of distinct alternatives a
trained model will generate depends on the model and decoding settings.

## V2
Updated result using BART. BART model is uploaded in HuggingFace model hub.
| model         | BLEU1 | BLEU2 | BLEU3 | BLEU4 | ROUGEL |
|---------------|-------|-------|-------|-------|--------|
| BERT DG       | 35.30 | 20.65 | 13.66 | 9.53  | 31.11  |
| BERT DG pm    | 39.81 | 24.81 | 17.66 | 13.56 | 34.01  |
| BERT DG an+pm | 39.52 | 24.29 | 17.28 | 13.28 | 33.40  |
| BART DG       | 40.76 | 26.40 | 19.14 | 14.65 | 35.53  |
| BART DG pm    | 41.85 | 27.45 | 20.47 | 16.33 | 37.15  |
| BART DG an+pm | 40.26 | 25.86 | 18.85 | 14.65 | 35.64  |
* higher is better

| model         | Count BLEU1 > 0.95 |
|---------------|--------------------|
| BERT DG       | 115                |
| BERT DG pm    | 57                 |
| BERT DG an+pm | 43                 |
| BART DG       | 110                |
| BART DG pm    | 60                 |
| BART DG an+pm | 23                 |
| Gold          | 12                 |
* lower is better

## Trained Model and Code Example
### BART
Distractor: https://huggingface.co/voidful/bart-distractor-generation  
Distractor PM: https://huggingface.co/voidful/bart-distractor-generation-pm  
Distractor AN+PM: https://huggingface.co/voidful/bart-distractor-generation-both  

#### Generate three BART distractor candidates

Use PyTorch and Transformers in a separate environment from the original
BERT/tfkit experiments. The published Hugging Face model does not need
`nlp2go` or `tfkit` for this inference path.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_id = "voidful/bart-distractor-generation-pm"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
model.eval()

context = "Maya brushes her teeth after breakfast but before going to school."
question = "When does Maya brush her teeth?"
answer = "After breakfast."
prompt = f"{context} </s> {question} </s> {answer}"
inputs = tokenizer(prompt, return_tensors="pt")

if inputs["input_ids"].shape[-1] > model.config.max_position_embeddings:
    raise ValueError("Shorten the context while keeping the question and answer.")

output_ids = model.generate(
    **inputs, num_beams=3, num_return_sequences=3, max_new_tokens=32
)
distractors = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
print(distractors)
```

This requests three candidates; it does not guarantee three distinct or valid
distractors. Review the candidates and remove duplicates and correct answers
before using them as choices. Input limits count tokenizer tokens, including
special tokens, not characters. The BART input budget is 1,024 tokens; it
includes the context, question, and answer. For a longer passage, choose a
relevant paragraph or window and preserve the question and answer.

### BERT 
Trained model available on release:  
https://github.com/voidful/BDG/releases/tag/v1.0

Colab notebook for using pre trained model:  
https://colab.research.google.com/drive/1yA3Rex9JHKJmc52E3YdsBQ4eQ_R6kEZB?usp=sharing

## Citation

If you make use of the code in this repository, please cite the following papers:

    @inproceedings{chung-etal-2020-BERT,
    title = "A {BERT}-based Distractor Generation Scheme with Multi-tasking and Negative Answer Training Strategies.",
    author = "Chung, Ho-Lam  and
      Chan, Ying-Hong  and
      Fan, Yao-Chung",
    booktitle = "Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: Findings",
    month = nov,
    year = "2020",
    address = "Online",
    publisher = "Association for Computational Linguistics",
    url = "https://www.aclweb.org/anthology/2020.findings-emnlp.393",
    pages = "4390--4400",
    abstract = "In this paper, we investigate the following two limitations for the existing distractor generation (DG) methods. First, the quality of the existing DG methods are still far from practical use. There are still room for DG quality improvement. Second, the existing DG designs are mainly for single distractor generation. However, for practical MCQ preparation, multiple distractors are desired. Aiming at these goals, in this paper, we present a new distractor generation scheme with multi-tasking and negative answer training strategies for effectively generating \textit{multiple} distractors. The experimental results show that (1) our model advances the state-of-the-art result from 28.65 to 39.81 (BLEU 1 score) and (2) the generated multiple distractors are diverse and shows strong distracting power for multiple choice question.",
    }


## Environment Setup

`requirement.txt` describes the historical BERT training environment; do not
combine it with the BART training versions below or with current Transformers
in one environment. If an old notebook reports that `nlp2go` cannot import
`cached_path` from Transformers, this comes from the legacy inference stack.
The historical `nlp2go` 0.4.15 workaround is described in
[#13](https://github.com/voidful/BDG/issues/13); for standalone BART inference,
prefer the Transformers-only example above. The original BERT setup uses a
512-token input budget and does not support arbitrary-length paragraphs.

```bash
pip install -r requirement.txt
```

## Data preprocessing for training

From `data_preprocessing`, unpack [the RACE distractor files](https://github.com/Yifan-Gao/Distractor-Generation-RACE)
under `distractor/`. Each JSON line can also represent a single distractor. Fields
`article`, `question`, `answer_text` and `distractor` accept strings or token lists.
Rows sharing the same article, question and answer are grouped within each file.

```bash
python convert_data.py
python convert_data_bart.py
python dataset_stat.py processed_data/race_train_updated_cqa_dsep_a_bart.csv
```

These commands use Transformers to load the BERT or BART tokenizer. Supply
`--tokenizer PATH` for a local tokenizer. The default combined text budget is
512 tokens for BERT and 1,024 for BART, before any extra tokens added by training.
Only the article is shortened. `--plain` skips this check entirely. Use
`--input FILE_OR_DIRECTORY` to select files and `--outdir DIRECTORY` to choose
where to write them. Running again replaces matching CSVs. The statistics script
counts word runs and punctuation, independent of the training tokenizer.
For a historical example see the [analysis directory](distractor%20analysis/).

## Train Distractor Generator
### BART
Run from `data_preprocessing/processed_data` using tfkit==0.7.0 and transformers==4.4.2.
```bash
tfkit-train --savedir ./race_cqa_gen_d_bart/ --train ./race_train_updated_cqa_dsep_a_bart.csv --test ./race_test_updated_cqa_dsep_a_bart.csv --model seq2seq  --config facebook/bart-base --batch 9 --epoch 10 --grad_accum 2 --no_eval;
tfkit-train --savedir ./race_cqa_gen_d_bart_pm/ --train ./race_train_updated_cqa_dsep_a_bart.csv --test ./race_test_updated_cqa_dsep_a_bart.csv --model seq2seq  --config facebook/bart-base --batch 9 --epoch 10 --grad_accum 2 --no_eval --likelihood pos;
tfkit-train --savedir ./race_cqa_gen_d_bart_both/ --train ./race_train_updated_cqa_dsep_a_bart.csv --test ./race_test_updated_cqa_dsep_a_bart.csv --model seq2seq  --config facebook/bart-base --batch 9 --epoch 10 --grad_accum 2 --no_eval --likelihood both;
```

### BERT
using environment from `requirement.txt`   
run the following in main dir:  
### Train BDG Model
```bash
tfkit-train --maxlen 512 --savedir ./race_cqa_gen_d/ --train ./data_preprocessing/processed_data/race_train_updated_cqa_dsep_a.csv --test ./data_preprocessing/processed_data/race_test_updated_cqa_dsep_a.csv --model onebyone --tensorboard  --config bert-base-cased --batch 30 --epoch 6;
```
### Train BDG AN model
```bash
tfkit-train --maxlen 512 --savedir ./race_cqa_gen_d_an/ --train ./data_preprocessing/processed_data/race_train_updated_cqa_dsep_a.csv --test ./data_preprocessing/processed_data/race_test_updated_cqa_dsep_a.csv --model onebyone-neg --tensorboard  --config bert-base-cased --batch 30 --epoch 6;
```
### Train BDG PM model
```bash
tfkit-train --maxlen 512 --savedir ./race_cqa_gen_d_pm/ --train ./data_preprocessing/processed_data/race_train_updated_cqa_dsep_a.csv --test ./data_preprocessing/processed_data/race_test_updated_cqa_dsep_a.csv --model onebyone-pos --tensorboard  --config bert-base-cased --batch 30 --epoch 6;
```
### Train BDG AN+PM model
```bash
tfkit-train --maxlen 512 --savedir ./race_cqa_gen_d_both/ --train ./data_preprocessing/processed_data/race_train_updated_cqa_dsep_a.csv --test ./data_preprocessing/processed_data/race_test_updated_cqa_dsep_a.csv --model onebyone-both --tensorboard  --config bert-base-cased --batch 30 --epoch 6;
```
### Eval generator

The BART versions listed above are training references, not interchangeable
evaluation environments. To compare tfkit releases, first generate and save
predictions, then score the **same** predictions against the **same** references
with both metric implementations. Separately, compare decoding time with the
same checkpoint, data order, decoding settings, batch size, and device, excluding
model loading. Record exact package versions and preprocessing. The differences
reported in [#10](https://github.com/voidful/BDG/issues/10) have not been
independently reproduced here.

```bash
tfkit-eval --model model_path --valid ./data_preprocessing/processed_data/race_test_updated_cqa_dall.csv --metric nlg
```

## Distractor Analysis
Inside `distractor analysis` folder
-  `preprocess_model_result.py` for result preprocessing and statistics.
-  `normalize_jsonl_file.py` merge different model result with same question and context.
-  `create_rank_dataset.py` prepare data for Entropy Maximization.

## RACE MRC
### Preparation
```bash
git clone https://github.com/huggingface/transformers
cp our transformer file into huggingface/transformers
```

### Training Multiple Choice Question Answering Model
Based on the script [`run_multiple_choice.py`]().
Download race data
Train   
```bash
#training on 4 tesla V100(16GB) GPUS
export RACE_DIR=../RACE
python ./examples/run_multiple_choice.py \
--model_type roberta \
--task_name race \
--model_name_or_path roberta-base-openai-detector  \
--do_train  \
--do_eval \
--data_dir $RACE_DIR \
--learning_rate 1e-5 \
--num_train_epochs 10 \
--max_seq_length 512 \
--output_dir ./roberta-base-openai-race \
--per_gpu_eval_batch_size=9 \
--per_gpu_train_batch_size=9 \
--gradient_accumulation_steps 2 \
--save_steps 5000 \
--eval_all_checkpoints \
--seed 77 
```

### Eval QA & Get entropy ensemble result
```bash
export RACE_DIR=../multi_dist_normalized_jsonl/xxx.jsonl
python ./examples/run_multiple_choice.py \
--model_type roberta \
--task_name race \
--model_name_or_path ../roberta-base-openai-race/  \
--do_test \
--data_dir $RACE_DIR \
--max_seq_length 512 \
--per_gpu_eval_batch_size=3 \
--output_dir ./race_test_result \
--overwrite_cache
```


