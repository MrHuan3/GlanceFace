# GlanceFace

This is a PyTorch implementation of **GlanceFace** proposed by our paper [Knowing You at First Glance: Learning Apparent Personality from Faces](https://arxiv.org/abs/2607.14631)" accepted by PRCV26.

---

### Environment

- Python
- Pytorch
- Transformers
- Qwen3-VL-Embeddings-2B

---

### Dataset

Please download the  dataset from [HuggingFace](https://huggingface.co/datasets/MrHuan3/GlanceFace-MBTI) or [Baidu Drive](https://pan.baidu.com/s/1OxfUGFJwC-1cBQMnzc75ow?pwd=8qsd) (password: 8qsd).

### Model

Please download the model from [GoogleDrive](https://drive.google.com/file/d/1YCj4qyEu_z9PsgaDEJO1U8giPuYgseFp/view?usp=sharing) or [Baidu Drive](https://pan.baidu.com/s/17am-ZPDOE80qGTYZE16qfw?pwd=gbcc) (password: gbcc).



---

### How to run the codes

#### Train

```bash
bash ddp_train.sh
```

#### Evaluation

```bash
bash eval_model.sh
```

---



### Citation

If you find our code useful, please generously cite our paper.

```
@misc{chen2026knowingglanceinferringapparent,
      title={Knowing You at First Glance: Inferring Apparent Personality from Faces}, 
      author={Shuhuan Chen and Xiangyu Zhu and Weisong Zhao and Haichao Shi and Xiao-Yu Zhang and Zhen Lei},
      year={2026},
      eprint={2607.14631},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.14631}, 
}
```
