# BT5153 Applied Machine Learning for Business Analytics

#### NUS, MSBA / Spring 2027

## Content

In Spring 2027 this course is about AI agents: what they are, how they change the way work gets done, and how to design and use them well. An agent is a language model that can take actions: it reads files, calls tools, runs steps and comes back with a result. We cover enough of how language models work to predict what an agent will do and to notice when it is wrong, then spend most of the term on the parts that make an agent useful and safe: tools, the agent loop, retrieval and memory, context and skills, coding agents, evaluation, guardrails, and the redesign of work around all of these.

Students come to this course with very different backgrounds. Each lecture comes with an exercise that can be done without code.

Two ideas run through every lecture:

- **If you send it, you sign it.** AI has made producing work cheap. It has not made checking cheap, and it cannot take responsibility. Everything you hand in is graded on what you can explain and defend.
- **Train, don't just learn.** Knowledge is now nearly free to obtain. The abilities to specify a task, decide what to delegate, check work you did not watch, and tell good output from plausible output are not. We will ask you to practise, and to show in person what you can do.

### How the course runs

- **Ten lectures** of two hours each. Each one builds a mental model: just enough of how the thing works to predict what it will do, and to notice when it is wrong.
- **In-class quizzes**: short, multiple choice, and not announced in advance.
- **An exercise with each lecture** to try yourself.
- **A project demo day** on 16 April, in person.

### Contact Information:

- Lecturer: Rui Zhao, [diszr@nus.edu.sg](mailto:diszr@nus.edu.sg)
- TA: Dingyu Shi, [dingyushi@u.nus.edu](mailto:dingyushi@u.nus.edu)
- TA: Yang Ding, [yding@u.nus.edu](mailto:yding@u.nus.edu)

### Prerequisites:

- Basic knowledge in Python programming. The quizzes and exercises do not require it; the labs and assignments are easier with it, and you may use AI coding tools throughout
- Basic math knowledge

### Links

- [Assessment](#assessment)
- [Schedule](#schedule)
- [References](#references)
- [Course policy](material/coursepolicy.md), including how AI tools may be used
- [Group project](project/project.md)
- [Honor Code](honorcode.md)
- [Canvas](https://canvas.nus.edu.sg/): **please check that you are enrolled.**

Slides and exercises for each lecture are added to this site every week during the term.

## Assessment

### In-class Quizzes (10%)

Short multiple-choice quizzes are held in class during the term. They are not announced in advance. Each quiz covers the lecture before it and is marked on your score. The questions are shown on the slides, and you submit your answers through an online form.

### Individual Assignments (55%)

There are two assignments and a mini project. Details will be released on Canvas.

- **Credit**:
  - Assignment 1, Steer and Equip (20%): make a small model do a set of tasks reliably, first through prompt design alone, then with a tool
  - Assignment 2, Write it down (10%): turn a piece of your own work into a skill an agent can follow, and test it yourself
  - Mini Project, Evaluate (25%): measure an agent, find where it fails, and improve it once

In Assignment 1 and the mini project, the model being tested is a small one that runs on your laptop. Any AI tool may help you build.

Assignment 1 and the mini project each end with a **check-off**: ten minutes, one-on-one with a TA, in which you run your work on a new input, make one small change, and explain one decision. The input is drawn at random, so each student gets a different one. Most of the mark for those two pieces comes from the check-off.

### Group Project (35%)

You are required to form a project group with 4-5 members. Students can form their own teams. If a student can’t find a partner, we will team you up randomly (send an email to our TAs). Your task is to build an agent, or redesign a workflow around one, for a real business problem, to evaluate it, and to defend it. More detailed information can be found [here](project/project.md).

- **Credit**:
  - Project proposal (3%)
  - Demo day, as a group (7%)
  - Written question on demo day, on your own (15%)
  - Project final report (10%)

## Schedule

Classes are on Fridays. Class venue: to be announced.

| **Date** | **Topic** | **Assessment** |
| --- | --- | --- |
| 15&nbsp;Jan | Lecture 1: Agents, Work, and the Part You Can't Outsource |  |
| 22&nbsp;Jan | Lecture 2: Inside the Model: How LLMs Read, Predict and Learn |  |
| 29&nbsp;Jan | Lecture 3: Steering the Model: Prompts, Reasoning and Workflows | Assignment 1 out |
| 5&nbsp;Feb | No class: Chinese New Year eve |  |
| 12&nbsp;Feb | Lecture 4: Tools and MCP: How Agents Act |  |
| 19&nbsp;Feb | Lecture 5: The Agent Loop: Planning, Reflection, and Workflow vs Agent |  |
| 26&nbsp;Feb | No class: recess week | Project proposal and Assignment 1 due |
| 5&nbsp;Mar | Lecture 6: Knowledge and Memory: Retrieval, RAG and What Agents Remember | Assignment 1 check-offs |
| 12&nbsp;Mar | Lecture 7: Context Engineering and Skills: Writing Down How Work Gets Done | Assignment 2 out. Assignment 1 check-offs |
| 19&nbsp;Mar | Lecture 8: Coding Agents: From Vibe Coding to Building Your Own Tools | Mini project out |
| 26&nbsp;Mar | No class: Good Friday | Assignment 2 due (Thu 25&nbsp;Mar) |
| 2&nbsp;Apr | Lecture 9: Evaluating Agents: How Do You Know It Is Right? |  |
| 9&nbsp;Apr | Lecture 10: Trust: Guardrails, Security and Multi-Agent Systems | Mini project due (12 noon) |
| 16&nbsp;Apr | **Project demo day** | Mini project check-offs earlier this week. Group demo and written question |
| 23&nbsp;Apr | No class: reading week |  |
| 30&nbsp;Apr | No class: exam period | Project final report due |

Assignment and check-off dates are provisional until confirmed on Canvas.

## References

There is no textbook. Products in this field change every few months, so the readings are mostly essays, engineering posts and reports. The reading for each class is given in the week before.

### Recommended Books

1. **[Hands-On Large Language Models: Language Understanding and Generation](https://www.oreilly.com/library/view/hands-on-large-language/9781098150952/)**
2. **[Dive into Deep Learning](https://d2l.ai/index.html/)**

### Blogs & Videos & Podcasts

- [Anthropic Engineering](https://www.anthropic.com/engineering) – How agents are built in practice: tools, context, evaluation, containment.
- [Simon Willison’s Weblog](https://simonwillison.net/) – The best independent running record of what changed and why it matters.
- [One Useful Thing](https://www.oneusefulthing.org/) – Ethan Mollick on working and managing with AI.
- [Hamel Husain’s Blog](https://hamel.dev/) – Evaluation of AI products, explained from practice.
- [Lilian Weng’s Blog](https://lilianweng.github.io/) – In-depth surveys on agents and LLMs.
- [Latent Space](https://latent.space/) – What practitioners are building, with numbers.
- [Jay Alammar’s Blog](https://jalammar.github.io/) – Visual explanations of transformers and deep learning concepts.
- [Andrej Karpathy’s Youtube](https://www.youtube.com/@AndrejKarpathy) – High-quality videos on deep learning and LLMs.
- [How I AI](https://open.spotify.com/show/4aRP2XSavdtrLG5FZoonOK) - How people actually use AI tools to improve the quality and efficiency of their work.

### Free short courses

- [Claude Academy](https://academy.claude.com/courses) – Short courses on AI fluency, agent skills, MCP and evaluation. Several need no code.
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) – For those who want to build agents in Python.

If you are not proficient in python, you may find [some tutorials](material/coding.md) helpful.
