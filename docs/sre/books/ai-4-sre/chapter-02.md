# The SRE Manifesto

## AI for DevOps and Site Reliability Engineering

Version: `2024-01`

### Chapter 02 - AI/ML Strategies and Models

Using artificial intelligence (AI) or machine learning (ML) for personal productivity has many advantages and benefits in front of fewer challenges. Regardless, embracing AI on an enterprise scale has a considerably higher magnitude of problems and questions. When implementing AI company-wide, we must select a proper strategy framework, establish certain practices around AI-enabled application development and AI-powered solutions, and set a repeatable model that promotes a continuous cycle of AI-based and AI-focused improvements in many areas.

This chapter helps the reader to discover the current large-scale AI adoption strategies, practices, and models. Explains the Artificial Intelligence for IT Operations (AIOps) model and how it's been there for a long time. We discuss AI model operationalization (ModelOps), an emerging approach for full AI adoption and governance. Also, we grasp Large Language Model Operations (LLMOps), another rising method for enterprise-level AI embracement. Finally, this chapter explores the Chat-based Operations (ChatOps) model and how it gives AI an avatar.

In this chapter, we're going to cover the following main topics:

* AI adoption strategies
* AIOps model
* ModelOps approach
* LLMOps approach
* ChatOps strategy

Let's start by understanding the general adoption strategies for enterprise AI.

## AI adoption strategies

Enterprise AI demands a general strategy framework for full-scale adoption, management, and control. Although the aim is the entire company, most of the frameworks start with addressing the less complex areas first. Then, scale the framework for more complicated use cases in a ramp-up manner.

We will divide the preceding framework into two sections and provide details on each:

* AI business development roadmap
* AI capability maturity model

We begin by looking at the business strategy.

### AI business development roadmap

One essential aspect of any AI/ML strategy is to enable and equip people with skills and abilities. Transformation happens with having employees capable of using and understanding AI tools and ML models. The market envisions the AI/ML engineers responsible for creating the AI capacity inside a company. Still, we prefer to think more about AI-enabled DevOps and site reliability engineers.

Another critical component of the AI strategy plan is the technology stack. AI technology is in constant ebullition right now. Hyperscalers offer unique AI/ML services on their cloud platforms, expanding their services portfolio frequently. A new AI services provider company is born every week, and we see the announcement of new AI tools almost daily. In this scenario, the strategic plan cannot focus on specific technologies and tooling but tell the objective criteria and functionalities of best-fit technology for an industry sector and core business domain.

We must select an operating model for AI-enabled applications and solutions in the business development roadmap, an agile and neat way to represent a strategy plan. That collection of operational standards will signalize the paths for data governance and operationalizing AI/ML models.

In the diagram below, you can see the main components of a typical AI adoption roadmap:

![2.1](./assets/chapter2-1a.png)
Figure 2.1 - The AI/ML business development roadmap components

You can see in the color legend that we divided this roadmap's ten steps by their core knowledge area: people, process, or technology focus. Let's explore each of them in the following sub-sections.

#### Understand AI/ML company-wide

The first step on any adoption journey is comprehending the people, process, and technology requirements to enable artificial intelligence within a company. This step has at least two levels: creating awareness and generic knowledge of AI/ML across the enterprise. All hands on deck should embark on this journey by understanding the AI technology and processes to govern it on a high level. The second level is to have an enablement team with AI-versed professionals to spread the word. Usually, they are called evangelists or champions.

#### Identify AI leadership

The famous saying, "A dog with two owners dies of hunger," explains why a leader with the appropriate authority level should own all AI projects inside a company. While all members are responsible for learning and applying AI concepts, a single authority is responsible for driving the implementation of AI capability inside the organization.

#### Establish an AI center of excellence

A centralized oversight organization must exist to foster, standardize, and curate AI/ML initiatives inside an enterprise. This body is responsible for defining and documenting the AI governance model and its processes, establishing the AI standards, templates, and technology stack, and selecting the operating models to operationalize AI-enabled solutions and applications inside a company. It works very similarly to Project Management Offices (PMOs) and Open-Source Project Offices (OSPOs), so they share practices and principles. The AI Center of Excellence (CoE) must be mandated to enforce the AI governance model across all teams.

> Important note: Sometimes, it's challenging to establish an AI CoE at scale quickly, with endorsement, support, and commitment from all the lines of businesses (LOBs) that need to participate. Any CoE formation takes time and may warrant forming a guild-and-chapters model where LOBs have representatives for their chapters that understand their data and requirements for AI.

#### Define responsible AI and ethics

There is a significant concern in the technology industry regarding ethical AI. Since it's possible to have AI/ML models with biased estimations and generations, this becomes a priority for all businesses endeavoring in AI. One of an AI CoE's first tasks is defining the organization's Responsible AI (ethics goals) statement. International organizations and standardization bodies constantly develop and publish responsible AI frameworks as self-regulatory initiatives. Governments are also promulgating acts and regulations for AI. Two significant examples are the United States Presidency Executive Order on Safe, Secure, and Trustworthy Development and Use of Artificial Intelligence (issued on October 2023) and the European Union Artificial Intelligence Act (EU AI Act) - see Further Reading section. Regardless of which regulation is in effect, they should follow the principles of Responsible AI:

* Privacy: AI respects individual and data privacy.
* Reliability: AI is reliable, resilient, and robust.
* Accountability: Developers and engineers are accountable for their AI, and there's AI governance in place.
* Security: AI does not harm and follows a proportional usage.
* Fairness: AI decisions are monitored for bias and discrimination, and no data manipulation exists.
* Explainability: There's adequate documentation for ML algorithms, training, and testing data. All AI decisions are explainable.
* Transparency: There's a disclaimer of AI employment on all business processes.
* Human oversight: Humans are in charge of the AI processes, and all AI applications are lawful.

#### Identify business needs and objectives

Which business transactions could potentially benefit from applying AI? Which business decisions can an AI service speed up? Think about the problem domains AI/ML models can help with high efficiency like regression, classification, estimation, recommendation, and content generation. Then, set the business objectives for improving the throughput with AI.

#### Map currently available data

Data is the fuel for AI! We need to understand which data is available and which one is missing. Is there enough historical data to train an AI/ML model with minimum levels of quality and completeness? Are the data governance model and data pipelines prepared for AI ingestion? Which types of data are at your disposal? We need to understand if structured data is available or only unstructured and if we need to apply any data transformations before using AI.

#### Gather and train a skilled team

People shift the world, not the processes! With talented people, we will avoid chronic paralysis in the AI adoption plan. It starts by defining the job roles and personas necessary to handle AI business objectives, technology stack, and governance. Develop or acquire the education materials and learning paths for those roles. Then, ensure a career for those people and a retention policy. If the organization already has DevOps or site reliability engineers, it can easily enable them in AI instead of forming specific AI engineers. The AI CoE must also accredit or certify people in the AI profession to keep their knowledge and experience in check.

#### Select the proper technology stack

With AI data scientists and engineers, we evaluate the numerous AI/ML products, suites, and technologies available in the market. Which ones match your business needs and objectives? Here, the make-or-buy decision also happens. For instance, due to data-in-rest constraints, you may utilize an on-premises solution instead of a cloud-native application.

#### Pick up operating and governance models

The next hurdle in the AI adoption roadmap is operationalizing AI/ML models. For that, we need a comprehensive operating model that covers the whole AI-based solution lifecycle, from design to implementation to manage AI/ML models. Many market standards, such as AIOps, ModelOps, MLOps, and LLMOps, are available. We talk more about them throughout this chapter.

Besides that, the AI CoE must establish an AI governance framework that may or may not include data governance. This discussion is beyond the scope of this book, but we offer three reference norms:

* AI risk management focus: US National Institute of Standards and Technology (NIST) Artificial Intelligence Risk Management Framework (AI RMF 1.0) - https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf
* AI security management focus: US Cybersecurity & Infrastructure Security Agency (CISA) Roadmap for AI - https://www.cisa.gov/resources-tools/resources/roadmap-ai
* Holistic AI governance: Singapore Personal Data Protection Commission (PDPC) Model AI Governance Framework - https://www.pdpc.gov.sg/help-and-resources/2020/01/model-ai-governance-framework

> Important note: When we wrote this book, consulting companies sold services around customized AI governance frameworks, and general reference models were scarce.

#### Run AI experiments and prototypes

The last step is running AI/ML experiments and developing AI-based solution prototypes. This roadmap hurdle is a continuous cycle of improving decision-making time by first operating AI through small pilot projects. After a failed experiment, the AI CoE learns what doesn't work, which is invaluable from an agile perspective. With a successful experiment, we need to scale the experiment by increasing its scope and expanding the target scenarios. For instance, we can translate scaling up an AI experiment to using a more intricate deep neural network on a machine learning model to have more inputs.

Let's check out how we measure the success of a strategy plan or business development roadmap implementation.

### AI capability maturity model

The Capability Maturity Model (CMM) is a methodology to refine a software development process. It describes a five-stage ladder of maturity levels for the software development process and practices. Although initially developed for the particular case of software development, it's generic enough for other correlated methods, including artificial intelligence implementation. We have adapted CMM to AI adoption maturity in the diagram below:

![2.2](./assets/chapter2-2.png)
Figure 2.2 - The AI Capability Maturity Model

By definition, there's no level zero in a CMM since we consider there's at least an intent to adopt AI. Maturity levels go from one to five, as shown. Let's discuss the conditions for each maturity level in the following sections.

#### Level one - Initial

At this level, processes are not organized or prepared for AI adoption. There are fewer quick-and-dirty practices for AI/ML models, usually from individual efforts to learn the new technology stack. AI is still gaining awareness inside the organization with a hyping around it. There's no center of excellence or leadership established for AI.

#### Level two - Repeatable

This level is about the repeatability of processes by defining, documenting, and publishing them as official standard operating procedures. The AI CoE has been established with executive leadership and top sponsorship to work on AI-related methods. It selected the operating and governance models for accelerating the AI implementation and defined the AI/ML technology stack. It also develops and publishes formal AI practices based on the existing requirements. AI/ML model experimentations and prototypes start to happen across the organization with the care of the AI CoE.

#### Level three - Defined

The AI CoE has documented and partially automated all AI-related activities, procedures, and processes. We have standardized practices across the organization, and teams are adopting them. The organization has deployed AI/ML models to the production environment to optimize business transactions or create service innovations. The AI governance and operating models are in place and integrated. That allows management and control of AI deployments, data, and AI/ML model lifecycle.

#### Level four - Measured

At this level, the AI CoE has complete visibility of the AI processes and practices by defining and monitoring key performance indicators. It refined AI/ML practices to improve their KPIs, changing to a metrics-driven approach. The AI-generated transformation and impact are captured in a quantifiable manner and used to determine the next steps.

#### Level five - Optimizing

The AI CoE maintains a continuous optimization cycle for AI processes, practices, and operating models at this level. The AI governance model is also improved based on the outcomes. It monitors AI/ML model customer, user, developer, and engineer feedback to comply with responsible AI principles.

Besides this modified CMM for AI, Gartner published its proprietary AI Maturity Model in 2019. Many companies are using it today to determine the AI evolutionary phase of their implementations. You can check it out in the Further reading section at the end.

We discussed the strategy plan, adoption roadmap, and maturity model for AI. In the next topic, we explore the AIOps approach, one of the first attempts to employ AI/ML in IT operations.

## AIOps approach

Gartner states, "AIOps combines big data and machine learning to automate IT operations processes, including event correlation, anomaly detection, and causality determination."

In other words, it's the combination of big data and ML to automate IT management processes. You can see the AIOps model representation in the diagram below:

![2.3](./assets/chapter2-3a.png)
Figure 2.3 - The AIOps approach diagram

There are four major components of AIOps: observe, engage, act, and continuous insights. We split this topic after those AIOps parts:

* Observe
* Engage
* Act
* Continuous insights

Let's start with the observe component.

### Observe

This component is intrinsically related to the site reliability engineering tenet of observability. It uses the monitoring capacity to gather metrics, events, logs, and traces (MELT) data from monitored devices, systems, and applications. The data quantity produced by telemetry and monitoring agents is compatible with the big data magnitude for modern workloads. The monitoring platform used by AIOps feeds MELT information to a data lake where there's a lake warehouse system to classify and normalize incoming data streams. It's essential to have historical data (what happened in the past) and real-time data (what's happening now) in the same data lake.

The observe component is also related to DevOps as we can apply AIOps observability to continuous integration/continuous delivery (CI/CD) pipelines. In this case, the MELT information differs significantly from the one collected in production systems.

Besides monitoring data, this component tracks the topologies of systems and solutions. It keeps a graph with which sub-systems connect to others for each application.

### Engage

This AIOps component has IT service management (ITSM) as its foundation. It is responsible for integrating AIOps into all IT management processes disciplined by a framework such as ITSM. For instance, it's common for any IT environment to have incident tickets, problem records, and change requests, the well-known incidents, problems, and changes (IPC) triplet. Also, the ITSM layer contains vital data points on system dependencies and configuration items (inventory).

AIOps platform stores ITSM data in the data lake as well. It uses this and MELT data to train, test, and refine machine learning models.

### Act

This component is where the AIOps platform makes decisions and takes actions based on the screened data from the data lake. If it doesn't have any native automation capacity, it must integrate with automation engines and platforms like Ansible and Terraform. AIOps can trigger runbooks, automata, or scripts to resolve incidents or implement change requests. This component allows for intelligent systems that are self-healing and self-upgrade, for example.

### Continuous insights

After we combine the other AIOps components and they entirely work, AIOps can produce insights (or predictions) upon the ingested and historical data. The AI functions become available as it trains and tests its causal, predictive, and correlation ML models. Some examples are:

* Performance analysis: Estimate current and projected application performance.
* Reliability analysis: Estimate current and future reliability index for each application component.
* Anomaly detection: Detect an abnormal trend in the MELT data before it becomes problematic.
* Correlation and contextualization: Correlate metrics, events, logs, traces, incidents, problems, and changes to a single entity or context.
* Blast radius analysis: Determine the affected sub-systems by an incident and its possible root cause origin.
* Topology self-discovery: Determine the graph and connections based on inventory and dependencies information.
* Change risk analysis: Estimate the change request risk based on its fields, historical data, and involved sub-systems.
* Knowledge management: Build a knowledge management database with the resolutions and root cause analysis for incidents, problems, and changes.
* Cost optimization: Estimate the optimal infrastructure sizes and locations based on the historical data.

All those functionalities allow an enterprise to operate IT using AI capability with efficiency and predictiveness. With generative AI, it's possible to uncover multiple other insights by querying the data lake using a large language model.

We investigate AIOps in depth in Chapter 7, Observability with AI. In the following section, let's talk about ModelOps as a way to manage and govern the entire lifecycles of AI/ML models.

## ModelOps approach

From the Gartner definition, "Artificial intelligence (AI) model operationalization (ModelOps) is a set of capabilities that primarily focuses on the governance and the full life cycle management of all AI and decision models. This includes models based on machine learning (ML), knowledge graphs, rules, optimization, natural language techniques, and agents. In contrast to MLOps (which focuses only on the operationalization of ML models) and AIOps (which is AI for IT operations), ModelOps focuses on operationalizing all AI and decision models."

By this definition, ModelOps is a generalization of MLOps, so what's MLOps in the first place? To understand the ModelOps approach and its dependency on MLOps, we divide this topic into two sections:

* Machine learning operations (MLOps)
* AI and decision models operationalization

We dig into MLOps first in the following section.

### Machine learning operations (MLOps)

MLOps is the application of DevOps processes, practices, and principles to machine learning models. In this paradigm, we treat an ML or deep learning model as a software product with the addition of data engineering. We depict MLOps in a simplified diagram below:

![2.4](./assets/chapter2-4.png)
Figure 2.4 - The simplified MLOps approach diagram

ML models require treated data, so it's common to see data pipelines under the DataOps disciplines as the initial feeders for these triple infinite cycles representing MLOps. The first continuous cycle, ML Design, is where we understand model requirements, use cases, and the data necessary for the business scenario. In the second cycle, we prepare the data, run features engineering, and then train and evaluate an ML model. In the Operations, the third cycle, we deploy the selected ML model and monitor models.

> Important information: DataOps is the application of DevOps processes, practices, and technologies to data using agile framework, automation, and software engineering methods. DataOps aims to create continuous improvement in the data analytics domain. Similarly to DevOps, we have DataOps and Data Reliability Engineers (specialized SRE on data) responsible for managing data pipelines and ensuring reliable production data. Without good data, there are no practical machine-learning models, thus the use of the DataOps framework in the tip.

We detail each of the three cycles as a workflow in the following sub-sections.

#### ML design

Here we have the designing steps for an ML model:

* ML use cases prioritization: Machine learning is not a silver-bullet solution appropriate for all types of problems. We need to prioritize top business problems that can benefit from applying an ML model.
* Requirements engineering: By understanding the business needs, we gather the requirements for datasets, data governance, ML algorithms, development and operations processes, AI governance, policies, and ethics (Responsible AI).
* Data acquisition: We check the availability of data pipelines with the required datasets. If there's none available, we need to build a new data pipeline to collect, manage, and transform raw data into suitable datasets for the ML model.

DevOps and SREs participate in this cycle by designing the necessary infrastructure, autoscaling, platforms, tools, security, packaging, versioning, monitoring, instrumentalization, and automation to build, test, deploy, and monitor ML models.

#### Model development

In this cycle, we have the steps for developing a new ML model to resolve a business problem:

* Data engineering: Additional data preparation and processing happens if necessary, such as data cleanup, normalization, validation, transformation, and movement through data pipelines. Data scientists can apply Exploratory Data Analysis (EDA), a method used to analyze and summarize datasets to visualize their characteristics. Also, minimally, we need training and testing data sets.
* Feature engineering: It involves extracting and transforming characteristics (variables) from data sets, such as car sizes, descriptions, accessories, fabrication years, and sales volumes, so you can use those features for training and predicting car prices, for instance.
* Model training and experimentation: With the model features defined, we train the model by trying different ML algorithms with the training dataset. Also, the model is finetuned (also known as hyperparameter optimization) to ensure satisfactory predictions or inferences.
* Model evaluation and scoring: We use the testing dataset to evaluate the model performance and accuracy, assigning a score.

DevOps engineers can implement continuous integration and building for those ML models by implementing CI/CD toolchains and developing automation scripts. Also, they can deploy the trained ML model and the associated ML prediction service into a test or pre-production environment for model testing, evaluation, and finetuning.

#### Operations

For this cycle, we have the steps for operating and managing functional ML models:

* ML model deployment: We deploy the ML model and its serving service/application to various environments, from test to staging to production. The necessary infrastructure either already exists or this step starts an infrastructure-building process.
* CI/CD pipelines: We can employ Continuous Integration/Continuous Delivery pipelines to fully automate the process from design to deployment into production and make it transparent to users.
* Model monitoring: We need to monitor the ML model performance and accuracy and the application and infrastructure layers.
* Model triggering: If something is wrong with the ML model, we need to detect that as soon as possible. In this case, we must start a model retraining process to fix model bias or when new datasets are available.

DevOps and SREs can develop release and deployment strategies like blue-green deployments, canary releases, or A/B testing for low-impact production upgrades. SREs build the observability capacity into the monitoring platform to measure ML model infrastructure and inference service performances using golden signals, including model correctness. They ensure high levels of reliability for CI/CD pipelines, production platforms, and ML models. We discuss MLOps in Chapter 15 - Optimize, Accelerate, and Secure ML Projects.

Now that you understand MLOps, let's check its generalization, ModelOps, in the following section.

### AI and decision models operationalization

While MLOps focuses on machine learning models that contain deep learning models, ModelOps brings scalability, standardization, and consistency across disparate AI and decision models regarding design, development, training, deployment, and monitoring. It's an enterprise capability that unifies multiple engineering, compliance, and business disciplines under ModelOps.

You can observe one form of depicting ModelOps in the diagram below:

![2.5](./assets/chapter2-5a.png)
Figure 2.5 - A possible depiction of the ModelOps diagram

In the center of the diagram, we have the triple infinite cycles for generic models. Contrary to MLOps, all processes, practices, and governance in those cycles aim for abstractions and generalizations that work on any model. Besides machine learning models, a ModelOps approach might work with graph, rule, heuristic, linguistic, agent-based, large language models, and other AI models.

ModelOps integrates engineering departments like DataOps, DevOps, and Site Reliability Engineering to collaborate and provide services to each model lifecycle stage. The end user may provide feedback, which is invaluable for checking the model's accuracy. Data scientists are responsible for designing and architecting the models on this paradigm. Business (lines of business) and compliance teams provide parameters and requirements for the models. Security specialists enforce policies in the pipelines, platforms, and monitoring and can specify security functions during the model design.

With those continuous cycles and integrations to various resources, creating an AI-enabled application pipeline is possible. Let's explore LLMOps as another subset of ModelOps in the next section.

## LLMOps approach

We can define Large Language Model Operations (LLMOps) as a specialization of Machine Learning Operations (MLOps). While the latter combines DevOps with machine learning models to automate processes into a delivery pipeline, LLMOps unites large language models (LLMs) with DevOps for the same purpose.

With the recent developments, LLMs use Foundation Models (FMs), pre-trained deep learning algorithms with massive datasets seized from the public internet. We create LLMs from adaptations of FMs for text-to-text generation. That allows the reusability of the same FM for multiple transformations, hence models. A text-based GenAI uses an LLM to chat with a human.

Another critical aspect of FMs is their deep neural network architecture called transformers. This architecture can process convoluted data like texts, images, videos, and audio. Many large language models today are transformer-based LLMs. Examples of LLMs using this architecture are Generative Pre-trained Transformer 4 (GPT-4) from OpenAI used by the ChatGPT program, Bidirectional Encoder Representations from Transformers (BERT), Text-to-Text Transfer Transformer (T5) both from Google, and Bidirectional and Auto-Regressive Transformer (BART) from Meta.

Although LLMOps and MLOps have similar workflows, LLMs pose more enormous challenges than typical ML models. In the table below we compare LLMOps and MLOps regarding specific characteristics.

![2.6](./assets/chapter2-6.png)
Figure 2.6 - A comparison between LLMOps and MLOps

You can see in the table that they address different types of designs and, therefore, business problems. If a foundation model is available, we have a small effort to adapt it to one or more LLMs since we don't have to train an FM. Despite that, a new discipline called prompt engineering is necessary to help boost LLM precision. Prompt engineering is a technique of creating structured text that a generative AI model can interpret and understand as part of the training.

The model deployment cycle in LLMOps is data-centric, where the primary goal of automation and integration is to build an LLM pipeline instead of deploying new LLMs (which is very expensive). We deploy new LLM services in production through this chain. On the other hand, MLOps focuses on moving ML models through the pipeline, making new models production-ready.

MLOps aims for accuracy and performance for the model monitoring cycle, while each origin FM will have different metrics in LLMOps. For example, an LLM for English-Spanish translation and an LLM for Python coding have distinct performance metrics.

This characteristic is not necessarily obligatory, but usually, we encapsulate LLM services behind an application program interface (API) where many apps can use them. At the same time, ML models are part of the serving programs. So, how we combine LLMs and ML models into software suites is different.

We dig into ChatOps, which is still the main interface to AI/ML models next.

## ChatOps strategy

ChatOps is a chat platform that connects people, processes, tools, and automation into a translucent and seamless organization using chatbots.

First, it talks about collaboration as its core value, and that happily aligns with DevOps and site reliability engineering philosophies where breaking the silos is the rule. It also means the ultimate goal is to facilitate synergy and teamwork among distinct technical and business roles during an IT service management event, say, an incident ticket.

The second part connects key standalone components: people, process, and technology (the renowned PPT framework). It emphasizes the technology pillar by breaking it into tools and automation. ChatOps is only feasible with them. The PPT framework helps balance and keep good relationships among those three elements, translating into organizational efficiency.

"A translucent and seamless organization" is something most, if not all, companies are trying to achieve where you can see and feel what's happening to the company systems through information radiators on-the-fly work without any or with a tiny number of obstacles. Imagine a place where you can deliver your services with minimum collateral work.

The last piece of this definition says we need a chat platform, formerly an instant messaging system. Several installments are in the market, including Slack, Microsoft Teams, MatterMost, Discord, etc. They are an evolution to simple instant messaging tools because they have APIs to extend their functionalities and behaviors through chatbots (specialized bots).

That's where AI/ML comes into the picture. Chatbots were (and are) our first interface with AI up to date; even before natural language processing came to reality, we talked with AI/ML models through a chatbot. With generative AI, chatbots returned to the spotlight as most large language models have a chat interface for human interaction. If implemented, integrating AI chatbot with DevOps pipelines or the AIOps platform would be a natural next step for ChatOps.

## Summary

AI/ML is undoubtedly changing how we work and live! We reached the end of the first part of this book - Introduction to AI for engineers.

This chapter discussed enterprise AI adoption strategies and a possible capability maturity model for AI. We examined the AIOps model and its importance for modern workloads. Then, we checked the ModelOps approach, which includes MLOps. Also, we compared the LLMOps approach, a specialized MLOps paradigm. Finally, we discussed the ChatOps strategy and how it's ever more relevant nowadays with GenAI.

You should explain a company's general strategies to adopt AI/ML fully. The different approaches to operationalizing AI/ML in companies that want to offer AI solutions. Understand each of them and when to use one or another.

In the next chapter, we start the DevOps part, where we will see many ways to apply AI to DevOps processes. We will talk about developing software with AI assistance.

## Further reading

You can expand and deepen your knowledge of AI/ML strategies and models. Find below some excellent sources of additional reading.

* You can download the AI strategy planner from Gartner at this link: https://www.gartner.com/en/information-technology/topics/ai-strategy-for-business
* You can visit the NIST Trustworthy & Responsible AI Resource Center here: https://airc.nist.gov/Home
* Learn more about Responsible AI by consulting the Boston Consulting Group (BCG) page at this link: https://www.bcg.com/capabilities/artificial-intelligence/responsible-ai
* Understand Responsible AI from a vendor-neutral perspective in the Responsible Artificial Intelligence Institute site: https://www.responsible.ai/
* You can check Garner's AI Maturity Model at this link: https://www.gartner.com/smarterwithgartner/the-cios-guide-to-artificial-intelligence
* To learn more about ModelOps, please visit Neptune AI blog post here: https://neptune.ai/blog/modelops
* You can read more about LLMOps from the Databricks glossary at this link: https://www.databricks.com/glossary/llmops
* Check the Executive Order on the Safe, Secure, and Trustworthy Development and Use of Artificial Intelligence here: https://www.whitehouse.gov/briefing-room/presidential-actions/2023/10/30/executive-order-on-the-safe-secure-and-trustworthy-development-and-use-of-artificial-intelligence/
* You can check the current EU AI Act text at this link: https://artificialintelligenceact.eu/the-act/

## End
