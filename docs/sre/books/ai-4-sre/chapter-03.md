# The SRE Manifesto

## AI for DevOps and Site Reliability Engineering

Version: `2024-01`

### Chapter 03 - Continuous Development with AI

Generative AI (GenAI), through large language models (LLMs), is helpful with many laborious problems where verbose texting is necessary. One of the critical areas where LLMs are shining nowadays is code generation. Examples of those labor-intense tasks are:

* Writing down well-known standard algorithms multiple times seems tedious.
* Documenting numerous lines of code resembles toil for most developers.
* Translating code from one programming language to another may take time and effort.

LLMs can alleviate some of this burden, but not without a toll, as we will see in this chapter.

DevOps and site reliability engineering require software development skills, including coding. DevOps engineers help with application development when needed and work on the automation of the delivery pipeline by coding scripts and automata. They also create a continuous development environment with tools and integrations to maximize the developers' productivity.

This chapter assists readers in understanding how to achieve continuous development with GenAI (focused on LLMs) aid. Discusses what AI can do for software development in general terms. Teaches how to use AI as a co-programmer. Gives practical knowledge on implementing GitHub Copilot. Also, it provides a valuable understanding of implementing the Code LLaMA.

In this chapter, we're going to cover the following main topics:

* Developing code with AI
* AI as co-programmer
* Practice: Implementing GitHub Copilot
* Practice: Implementing Code LLaMA

## Technical requirements

This chapter will discuss LLMs in detail with practice coding. At the end of this chapter, you'll find the two labs based on an Integrated Development Environment (IDE). We want to ensure you leave this chapter knowing how to implement LLMs to leverage the software development process. You will need the following for the lab:

* A laptop with access to the Internet
* Microsoft VS Code available on your laptop
* Git or GitHub Desktop installed on your laptop
* Python and PIP installed and configured

You can find all the files about this chapter on GitHub at https://github.com/PacktPublishing/AI-for-DevOps-and-Site-Reliability-Engineering.

Let's get into how we develop code with AI assistance.

## Developing code with AI

We have large language models at the intersection of AI and natural language processing (NLP). Since it can render human-language texts and speech, could it generate code based on a particular programming language? Yes, it can. It just needs to be trained for it. Programming languages and human idioms have semantic rules and vocabularies, so naturally, they are in the same AI problem domain.

Many working implementations of coding LLMs are available in the market, including a few outstanding examples, as shown below.

![3.1](./assets/chapter3-1b.png)
Figure 3.1 - Coding LLMs ecosystem with the most prominent examples

The above list is not comprehensive but contains serving applications related to the most prominent fine-tuned LLMs for generating code. The empty tiles represent future models that are in development. For the colored tiles, it's possible to deploy any of them to your environment, but it's paramount to understand how they construct code and what they can't do before selecting a proper solution.

With that in mind, we divide this section into the following topics:

* LLMs under the hood
* Generating code with an LLM
* From coding to software development
* LLM limitations and constraints

Let's start by taking a look at the architecture and segments of an LLM first.

### LLMs under the hood

LLMs are pre-trained and fine-tuned AI models. They rely on an intricate grid of neural networks called foundation models (FMs). The FM is trained with massive datasets and then fine-tuned for a specific purpose, such as machine translation or code generation. Fine-tuning takes a pre-trained model (an FM here) and further trains it on a targeted dataset. Fine-tuning aims to maintain the original capabilities of an FM while fitting it to serve more specialized use cases. Three examples of open-source licensed training datasets:

* The Pile (https://pile.eleuther.ai/): It's an 825 GiB dataset consisting of an English text corpus collected by Gao et al. in 2020. It has 22 subsets, one of which is programming language code from public GitHub repositories with more than 100 stars.
* Google BigQuery public datasets (https://cloud.google.com/bigquery/public-data): It's a collection of publicly available datasets that anyone can retrieve through the BigQuery framework. Those datasets span multiple knowledge domains, including medical, census, patents, programming languages, and books.
* Common Crawl (https://commoncrawl.org/): It's the Internet knowledge with over three billion pages and 100 PiB of data crawled from websites.

The quality of training data will significantly impact any LLM's accuracy and performance. Many commercial models use proprietary or treated public datasets to improve their performance. Depending on its purpose, companies may also generate their own datasets to train the model. Data quality indicators can be completeness, consistency, and freshness.

Most recent LLMs use the design of transformer neural architecture, revolutionizing this AI arena. A transformer is a novel deep-learning architecture developed by Google that can process sequential data such as text, audio, image, and video.

When an LLM, using this architecture, receives text input, for instance, "write a function that sums two numbers," the tokenizer component breaks it down in a machine-readable way. It makes each piece of that sentence a token (or vocable) represented by a number, such as breaking down a long string into a list of words and each word associated with an integer number. This tokenizing process is achieved based on the NLP algorithm, which passes those tokens through the transformer model as a vector representation through the embedding component. The position of each token in the vector is used to perform ordinary matrix operations in traditional computer science. The encoder produces intermediary states (hidden states), which the decoder processes to calculate the probability of the next vocables based on those. Finally, the tokenizer assembles the output text with the predicted tokens. The figure below shows this flow.

![3.2](./assets/chapter3-2a.png)
Figure 3.2 - Flowchart using transformer architecture LLM to generate texts

Let's talk about the main components of the above flowchart without going too deep.

#### Tokenizer

Strictly speaking, tokenizers are not part of the transformer model architecture, but they are necessary to map sentences into a vector of indexes and vice versa. Each vocable (word, punctuation, and symbol) turns in an index to the vocabulary matrix. For instance, the sentence "def hello_world(): print('Hello, world!')" becomes the vector [4299, 23748, 62, 6894, 33529, 30812, 10786, 15496, 11, 995, 0, 11537]. The LLM entries are integer numbers, each representing a vocable. The tokenizer also assembles a sentence out of a vector; using the vector above, we would have the following tokens: |def| hello|_|world|():| printf|('|Hello|,| world|!|')|. We used the symbol "|" to separate them. This tokenizer decoding method is how the LLM infers new sentences from the output vectors.

#### Encoder

The encoder is one of the main parts of the transformer architecture and is responsible for processing the input tokens. It contains an input embedding (word embedding) and multiple repeated blocks with different layers. For example, the first architecture design had six encoder blocks, but this number varies per implementation (CodeGen LLM has 20 blocks, for example). Each encoder repeated block has three primary layers:

* Multi-head attention (MHA)
* Feed-forward (multilayer perceptrons)
* Layer normalizations for each previous

Input/output embedding is a technique used to expand the meaning of each token. It's a neural network that maps tokens to word vectors. A word vector is a numerical representation of how often words appear next to each other. That way, the model infers a vector with possible sentence uses for each token.

MHA is a self-attention mechanism that allows a deep neural network to pay more attention to specific input tokens. This mechanism is employed in NLP tasks to capture dependencies and relationships within input sequences. For instance, a verb word may have more critical information for the code that an LLM needs to render.

Feed-forward is a deep neural network also called multilayer perceptrons. This kind of neural network helps with parallel computation, which is more challenging for convolutional and recurrent neural networks.

Layer normalizations help to keep equal distribution across all features for the inputs from the previous layer to the next one.

#### Decoder

The decoding process has an additional MHA layer to process the encoder outputs, fed through linear or non-linear (e.g., Sigmoid, SoftMax) activation functions to provide decoded results. The Linear will map those values to the vocabulary-based predictions, and SoftMax will transform such forecasts into token probabilities (the next most probable token). The decoder's purpose is to merge the encoder output states with the target output tokens and to make predictions on the next token—the encoder and decoder work together to take advantage of all trained repeated blocks.

Vaswani et al. first proposed the transformer model architecture in a paper called Attention is All You Need in 2017 (See the link in the Further reading section).

> Important note: It's not our intention to dissect an LLM by looking at each algorithm block from an actual implementation but to understand the essential functional parts inside one. For this purpose, we use the CodeGen LLM from Salesforce, maintained by Hugging Face, as a reference in the following sub-sections. You can find more information about CodeGen LLM at this link: https://huggingface.co/Salesforce/codegen-350M-mono.

Now that you have seen an x-ray of an LLM let's use an actual implementation.

### Generating code with an LLM

In this section, we get into practical by implementing a transformer-based LLM using Python (versions 3.8-3.10). We use the available demonstration code from our GitHub repository located at this link: https://github.com/PacktPublishing/AI-for-DevOps-and-Site-Reliability-Engineering/tree/main/Chapter03/codegen.

First of all, we need to install all the necessary libraries with the following command:

```console
$ pip install -r requirements.txt
```

Then, we run our first code-generator LLM based on the CodeGen LLM from Salesforce:

```console
$ python codegen-llm.py
```

This program will load the pre-trained and fine-tuned LLM for Python called Salesforce/codegen-350M-mono, which has 350 million trained parameters. It is possible to use a larger model with 16 billion parameters (Salesforce/codegen-16B-mono), which requires roughly 80 GB of memory and, thus, a non-affordable computer.

It will show the LLM architecture after it loads the model and paired tokenizer. We reproduced part of the output below.

Model summarization output:

```text
Model summary:
===========================================================================
Layer (type:depth-idx)                             Param #
===========================================================================
CodeGenForCausalLM                                 --
├─CodeGenModel: 1-1                                --
│    └─Embedding: 2-1                              52,428,800
│    └─Dropout: 2-2                                --
│    └─ModuleList: 2-3                             --
│    │    └─CodeGenBlock: 3-1                      --
│    │    │    └─LayerNorm: 4-1                    2,048
│    │    │    └─CodeGenAttention: 4-2             --
│    │    │    │    └─Dropout: 5-1                 --
│    │    │    │    └─Dropout: 5-2                 --
│    │    │    │    └─Linear: 5-3                  3,145,728
│    │    │    │    └─Linear: 5-4                  1,048,576
│    │    │    └─CodeGenMLP: 4-3                   --
│    │    │    │    └─Linear: 5-5                  4,198,400
│    │    │    │    └─Linear: 5-6                  4,195,328
│    │    │    │    └─NewGELUActivation: 5-7       --
│    │    │    │    └─Dropout: 5-8                 --
...
│    └─LayerNorm: 2-4                              2,048
├─Linear: 1-2                                      52,480,000
===========================================================================
Total params: 356,712,448
Trainable params: 356,712,448
Non-trainable params: 0
===========================================================================
```

You can see a repeated block of the LLM in the highlighted text above. It's slightly different from the original transformer architecture but follows the same principles. Next, we demonstrate the tokenizer encoding an input sentence into tokens based on the vocabulary and decoding the tokens back to vocables.

The second part contains the tokenizer summary in the same output, as shown below.

Tokenizer summarization output:

```text
Tokenizer summary:
Tokenizer vocabulary size is 50257
Dummy prompt: def hello_world(): print('Hello, world!')
Encoded:     [4299, 23748, 62, 6894, 33529, 3601, 10786, 15496, 11, 995, 0, 11537]
Round trip:  |def| hello|_|world|():| print|('|Hello|,| world|!|')|
```

In this model, we have 50,257 tokens in the vocabulary precisely. Also, you can see the indexes for each token in the sentence "def hello_world(): print('Hello, world!')" and the result of detokenizing the indexes vector back to vocables - |def| hello|_|world|():| print|('|Hello|,| world|!|')|. Notice that vocables can be words with spaces, punctuation, or symbols.

Finally, we see a user prompt in the console and the result code.

After the summarizations, the program will prompt for a sentence, either a function header or a description of the code's functionality.

User prompt and generated code:

```text
Enter a function signature or description: Write a function that capitalizes all letters from a string
Write a function that capitalizes all letters from a string. For example, if the input string is "the sky is blue", the output should be "blue is sky the".
"""
def capitalize_string(string):
    return string.capitalize()
print(capitalize_string("the sky is blue"))
```

You can play around with your first LLM. As possible suggestions, you can use the following items:

* Write a function that capitalizes all letters from a string
* Code a function that reads a file and capitalizes all initial letters of each word

Now that we have seen an LLM in action, how do we go from simply coding to complete development? We explore that next.

### From coding to development

Coding is the pillar of software development, but it's not all. In this section, we discuss other aspects of development that we must consider when adopting a coding LLM.

#### Methodology aspects

Either working in a DevOps or pure Agile shop, any LLM must adhere to their development practices. It's common to use LLMs to generate software tests or documentation as the first experimentation with AI-assisted development. If Test-Driven Development (TDD) is the norm, the LLM should render the test case before its related code.

#### Governance aspects

As of the time of writing this book, no AI-generated art is copyrightable. This ordinance means you cannot claim ownership over something an LLM generated, for example. That imposes a formal governance in the development process to handle generated assets. We recommend marking all files that have generated code accordingly to ease legal disputes. We used GitHub Copilot to render code for this book in the practice labs. We added the following comment:

```python
# This file contains code generated by GitHub Copilot and edited by a human.
```

> Important note: The generated code usually doesn't perfectly match the development process standards or may contain errors or security risks. It's up to the developer to fix those items, so we say a human has edited it.

#### Security aspects

Can an LLM generate code with vulnerabilities or malicious intentions? Absolutely yes. Again, the model may render code with faults if the training datasets have vulnerable code exemplars. Whether a human or LLM is coding, Source Code Analytics is necessary to scan source code for vulnerabilities and security threats.

Another type of attack inherent to LLMs is prompt injections. According to the OWASP Foundation: "Prompt Injection Vulnerability occurs when an attacker manipulates a large language model (LLM) through crafted inputs, causing the LLM to unknowingly execute the attacker's intentions. This can be done directly by "jailbreaking" the system prompt or indirectly through manipulated external inputs, potentially leading to data exfiltration, social engineering, and other issue." In the Further reading section, we point the readers to the OWASP top-10 security risks.

### LLM limitations and problems

Although LLMs are technological breakthroughs and the newest disruptive change in the technical professions, they are far from perfect. The first limitation is the required amount of computing resources to run LLMs. It's only possible today to use LLMs at scale by employing high-performance computers with hundreds of gigabytes of RAM and dozens of Graphical Processing Units (GPUs are CPUs specialized in vectorial calculations that happen all the time inside neural networks). This configuration alone increases the costs of any LLM runtime, even when we deploy them into cloud platforms.

A second limitation is the market's need for AI skills. With training DevOps engineers, SREs, software engineers, and cloud engineers on AI/ML technologies, it will scale enough to be adopted by companies. Hopefully, this book will help in this matter.

In terms of problems, LLMs suffer from hallucinations. A hallucination in this context is when an LLM throws a completely erroneous, nonsensical, or unrealistic text as an answer. Many studies correlate the causes and contributor factors for this LLM behavior, which is also significant for commercial models. A prompt injection can cause an LLM hallucination, but it can occur naturally due to problems in the training phase.

Another problem is LLM hypnosis, a prompt injection type that tricks LLMs into exposing confidential information or creating malicious/vulnerable code by playing nested games with a chat-based LLM.

With those limitations and problems, it's clear that human supervision to train the models and sample predictions is still required. Let's discuss how to use AI as a co-programmer next.

## AI as co-programmer

A single code-generator LLM may not be enough for an enterprise-class software development process. Many commercial programs rely on multiple LLMs and other ML models to provide a broad spectrum of services for development. Also, humans must check and supervise the AI work because of its limitations and responsible AI directives. Fully automated prediction checks and AI supervising AI are being discussed. Companies can use a GenAI system with various LLM and ML models as a co-programmer, which is a possible solution to overcome those restrictions.

We divide this theme into two sections:

* Multiple models approach
* Limited memory AI approach

Let's check which functionalities a co-programmer AI needs next.

### Multiple models approach

We usually have four main functionalities on a GenAI through various LLMs:

* Generation: GenAI generates lines of code based on a description in natural language.
* Transpilation: GenAI transforms code written in one language to another with a similar level of abstraction.
* Explanation: GenAI explains in detail what a block of code does.
* Refactoring: GenAI suggests improvements in the efficiency of a code block without modifying its original intent.

With those basic operations, a co-programming GenAI system goes beyond the code auto-completion in some IDEs. The latter uses a simple ML model to infer the following word in the line of code, while LLMs can generate entire blocks and sentences.

Another aspect is the programming languages the GenAI system can work with. It may need to read natural language and forge lines of code in many languages, including JavaScript, Go, Perl, PHP, Ruby, Swift TypeScript, and even Shell, besides Python.

It's possible to have a foundation model for generating code in multiple languages and fine-tune LLMs out of it for specific programming languages.

Below is an example of a GenAI system generating a complete development asset, including code, comments, and explanation. The first screenshot contains the resulting code and comments for each statement.

![3.3](./assets/chapter3-3a.png)
Figure 3.3 - Google Gemini's generated code and comments for the request

The second screenshot explains the generated code, including what it does and examples of how to use it.

![3.4](./assets/chapter3-4a.png)
Figure 3.4 - Google Gemini's generated explanation about the previous function

Google Gemini is a GenAI service available online at this link: https://gemini.google.com.

Next, let's check how the continuous development works.

### Limited memory AI approach

You can continue improving an LLM by conducting reinforcement training in the foundation model or fine-tuning a new LLM with historical data from the last interactions. In other words, we can utilize the code produced with AI help and refined by humans in such efforts. Having data pipelines under the DataOps disciplines is essential to move code back to the training dataset. We cannot use all code blocks for re-training or reinforcement training, but only the samples leading to high quality and security.

We may have a data privacy constraint if the AI system or LLM is hosted in the cloud. We want to keep your code samples private from everybody else. For that, we need to use a reactive machine approach. We rely on the current AI system performance and don't expect to improve it.

For example, according to GitHub's privacy statement, "neither your Prompts nor Suggestions will be shared or used as suggested code for other users of GitHub Copilot." Of course, publishing your code and the comments used to generate code through Copilot on a public repository may defeat this data privacy if not done consciously.

Now that you understand a co-programmer GenAI system let's get into practice.

## Practice - Implementing GitHub Copilot

We go into practice by exploring the AI system from GitHub called Copilot. You will need the following pre-requisite knowledge to appreciate this lab:

* Familiarity with JavaScript programming and GitHub
* Basic understanding of Microsoft VS Code IDE

We divide this practical lab into three sections:

* Lab architecture
* Lab contents
* Lab instructions

Let's begin with understanding the architecture of this lab first.

### Lab architecture

This lab uses Microsoft Visual Studio Code (simply VS Code) as an IDE. You will need to have it installed on a laptop. Furthermore, it uses Node.js and NPM for application development examples, but you can also use other programming languages.

![3.5](./assets/chapter3-5.png)
Figure 3.5 - GitHub Copilot lab architecture

The VS Code IDE has the GitHub Copilot plugin installed that communicates with the GenAI system through the GitHub platform. To do so, you will need a GitHub account and a subscription to Copilot.

### Lab contents

Enable Copilot for your GitHub personal account. You can sign up for free at the link below if you need a GitHub personal account.

https://github.com/

We assume you have one ready for the rest of the below instructions.

The first task is enabling the Copilot feature for your GitHub account; you can do that by selecting one of the pricing plans at this link: https://github.com/features/copilot#pricing. It's only free for verified students, teachers, and maintainers of popular open-source projects.

![3.6](./assets/chapter3-6.png)
Figure 3.6 - GitHub Copilot configuration

Next, you need to indicate whether or not you want the code suggestions coming from public code and if Copilot can use your snippets to improve the model (re-train it).

After you enable it for your GitHub account, the second task is to install Copilot into your preferred IDE. We use VS Code, but GitHub provides a package for other IDEs. The installation process with the VS Code tool is straightforward.

1. Open VS Code and click on Extensions in the left navigation panel.
2. Look for the copilot term and select the GitHub Copilot extension.
3. Use your GitHub credentials if you don't have any VS Code extension for GitHub yet.
4. Install it and make sure it's enabled globally.

![3.7](./assets/chapter3-7.png)
Figure 3.7 - Copilot plugin installed in the VS Code

You can see the list and specific installation procedure here - https://docs.github.com/en/copilot/using-github-copilot/getting-started-with-github-copilot. Also, you can download and install VS Code from this official website: https://code.visualstudio.com.

### Lab instructions

After you have the Copilot extension, it's time to test it. Just open a project folder or create a new one.

Then, create a new file; you can name it after copilot-test.js. If you don't have the JavaScript extension, you will be prompted to install it. Let's craft a comment that will trigger Copilot to generate code. Enter the following statement:

```javascript
// A function that reads a JSON file and returns the number of fields in the JSON object
```

Then, hit the Ctrl + Enter to see possible solutions in a separate window. By the way, you can see all the keyboard shortcuts for VS Code in this document. It can bring up to 10 possible recommendations. Check the one that matches your style and click on the Accept Solution link at the end of the section.

We will deploy a second LLM based on Code LLaMA in the next lab.

## Practice - Implementing Code LLaMA

We close this chapter by deploying our second LLM, Code LLaMA, from Meta. You will need the following pre-requisite knowledge to appreciate this lab:

* Familiarity with Python programming and GitHub
* Basic understanding of Microsoft VS Code IDE
* At least 32 GB of RAM (LLMs consume a lot of memory) in your laptop

We divide this first practical lab into three sections:

* Lab architecture
* Lab contents
* Lab instructions

Let's begin with understanding the architecture of this lab first.

### Lab architecture

This lab uses Python (versions 3.8-3.10) with libraries from the Python Package Index (PyPi): PyTorch (torch), transformers, and torchinfo. You will need to have the Python and PIP commands installed on a laptop with access to the Internet.

![3.8](./assets/chapter3-8.png)
Figure 3.8 - Code LLaMA LLM lab architecture

The PIP command pulls the packages from PyPi and installs them on the laptop. After PIP configures the libraries, we use the git command to clone the repository in GitHub, which contains the Python code used in this lab.

### Lab contents

You can clone the GitHub repository by entering the following command in your terminal:

```console
$ git clone git@github.com:PacktPublishing/AI-for-DevOps-and-Site-Reliability-Engineering.git
```

If you're using the GitHub Desktop, you can clone this URL: https://github.com/PacktPublishing/AI-for-DevOps-and-Site-Reliability-Engineering.

To access the Python content, go to this directory:

```console
$ cd AI-for-DevOps-and-Site-Reliability-Engineering/Chapter03/code-llama
```

Within this repository, there is a folder called Chapter03. All the content for this chapter resides there. This lab utilizes the code-llama-llm.py and requirements.txt files in the code-llama sub-directory:

```console
$ ls
code-llama-llm.py
requirements.txt
convert_llama_weights_to_hf.py
model-converter.sh
```

We are importing the above libraries mentioned. If you haven't installed them yet, you must execute the following command before you can use them:

```console
$ pip install -r requirerments.txt
```

Inside this directory, you're going to find the code-llama-llm.py file. It contains the following blocks: generator function, tokenizer and model loading, model summarization, tokenizer summarization, and prompt loop.

The following line of code defines which model to download:

```python
llm_name = "codellama/CodeLlama-7b-Python-hf"
```

Hugging Face maintains this model, but alternatively, you can download the model directly from Meta. However, you must use the model-converter.sh script to convert Meta's model to Hugging Face format. An example of usage would be:

```console
$ ./model-converter.sh CodeLlama-7b-Python/ CodeLlama-7b-Python-hf/ 7b
```

You can download it from this site after you fill out its form:

https://ai.meta.com/resources/models-and-libraries/llama-downloads/.

### Lab instructions

After the lab requirements are in place, it's time to run it. All you need to do is issue the following commands:

```console
$ cd code-llama
$ python code-llama-llm.py
```

The preceding command will render a model and tokenizer summarization and prompt for an input.

For instance, you can try the following combinations:

* Write a function that adds two matrices.
* Code a function that capitalizes only the initial letters of a given phrase.
* Code a function that reads a CSV file and presents it as a table on the screen.

Try to modify the sentences and check if you can improve the performance of this model. We hope you enjoyed this first lab!

## Summary

GenAI has been the flagship of AI since the advent of ChatGPT. LLMs are the engines of GenAI and the most critical piece in modern software development. DevOps engineers (and SREs) must harness this fantastic force of current technology.

We visited an x-ray of an LLM to understand better how GenAI generates code. We checked CodeGen in detail and how this actual LLM implementation renders Python code. Understand how to go from simple coding to continuous development using AI as a co-programmer to circumvent some LLM problems. We got practical knowledge on implementing GitHub Copilot and deploying the Code LLaMA.

You should be able to explain what an LLM is and how it's part of a GenAI system. You can employ LLMs to generate not just code but comments and explanations. Know how to move from coding to complete development to continuous development. You should be familiar with GitHub Copilot, CodeGen, and Code LLaMA in a practical manner.

The next chapter discusses AI applications to DevOps processes with continuous integration and build.

## Further reading

You can expand and deepen your knowledge of GenAI and LLMs. Find below some excellent sources of additional reading.

* Learn more about the CodeGen implementation in Python with the blog post below: https://nccgroup.github.io/ataraxy/ml103/NCCGroup_ML103_blog.html
* Check this good article on the transformer architecture for LLMs: https://deeprevision.github.io/posts/001-transformer/
* You can read the original article on the transformer architecture design for LLMs in the link below: https://arxiv.org/abs/1706.03762
* Read the most meaningful vulnerabilities and attack surfaces for LLMs from the OWASP foundation at this link: https://owasp.org/www-project-top-10-for-large-language-model-applications/
* Learn how Hugging Face maintains the Code LLaMA model at this link: https://huggingface.co/blog/codellama

## End
