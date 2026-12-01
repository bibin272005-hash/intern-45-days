# Day 1 – Learning Notes

**Program:** 45-Day AI Builder Program | **Day:** 01

**Topics covered:** Machine learning basics, shell and Git, linear algebra, how the internet works, and setting up my dev environment

## 1. Machine Learning – Introduction

Machine learning (ML) is a branch of AI where a computer learns patterns from data instead of being given step-by-step rules. A model is trained on examples, and then uses what it learned to make predictions on data it has never seen.

### Two common problem types

- **Regression:** predicts a continuous number, such as a house price, a temperature or a salary.
- **Classification:** predicts a category, such as whether an email is spam or not spam.

### Linear Regression

Linear regression is a supervised learning method that predicts a number by finding the relationship between the input and the output. With one input feature, the model is a straight line:

```text
y = wx + b
```

- `y` is the predicted output
- `w` is the weight (the slope)
- `x` is the input feature
- `b` is the bias (the intercept)

During training, the model works out good values for `w` and `b`.

### Gradient Descent

Gradient descent is how a model improves itself. It adjusts the parameters again and again in the direction that lowers the error.

- **Cost function:** a measure of how far the predictions are from the real values.
- **Gradient:** tells us how the cost changes when a parameter changes.
- **Learning rate:** sets the size of each update step. If it is too large, the model can jump past the minimum. If it is too small, training becomes very slow.

**Takeaway:** Linear regression shows how a model makes a prediction, and gradient descent shows how it gets better by shrinking its errors.

## 2. Shell and Developer Workflow

The shell is a program that lets me control the operating system by typing commands. The terminal is the window where I type them. Together they are handy for moving around folders, handling files and running developer tools.

### Basic commands

| Command | What it does |
|---|---|
| `pwd` | Shows the folder I am currently in |
| `ls` | Lists the files and folders here |
| `cd` | Moves into another folder |
| `mkdir` | Makes a new folder |
| `git status` | Shows the state of my Git repository |

### Git basics

Git is a version control system. It records the history of changes to my files so I can track progress and manage a project over time.

The basic workflow:

1. Run `git status` to see what has changed.
2. Stage the files I want to save.
3. Commit them with a clear message.
4. Push the commits to a remote repository such as GitHub.

**Takeaway:** The shell gives me direct control of my computer, and Git keeps a safe record of how my projects change.

## 3. Mathematics for Machine Learning

Linear algebra is the math behind much of machine learning.

### 3.1 Vectors

A vector is an ordered list of numbers. It can stand for a point, a direction, or a set of features. In ML, data is often stored as vectors.

### 3.2 Linear combinations

A linear combination means scaling vectors by numbers (scalars) and adding the results. For example:

```text
a(u) + b(v)
```

Here `a` and `b` are scalars and `u` and `v` are vectors.

### 3.3 Span

The span of some vectors is every vector you can reach by taking linear combinations of them.

### 3.4 Basis vectors

A basis is a set of linearly independent vectors that can build every vector in a space through linear combinations.

### 3.5 Linear transformations and matrices

A linear transformation moves vectors from one place to another while keeping the structure of the space linear. A matrix is a compact way to describe such a transformation and apply it to vectors. Looking at where the basis vectors land shows how the whole space is transformed.

**Takeaway:** Vectors, linear combinations, span, basis and matrices form the math foundation I need for machine learning.

## 4. How the Internet Works

The internet is a worldwide network of connected devices that exchange information.

### Client–server model

- **Client:** the device or app that sends a request, for example a web browser.
- **Server:** the machine that receives the request, processes it and sends back a response.

### Key ideas

- **IP address:** a number that identifies a device on a network so data can be routed to it.
- **Packets:** data is broken into small chunks called packets, which travel across the network and are put back together at the destination.

**Takeaway:** Clients, servers, IP addresses and packets are the basic pieces of internet communication.

## 5. Development Environment Setup

Today I also set up the tools I will use throughout the program.

| Tool | Why I use it |
|---|---|
| Python | The main language for AI and machine learning |
| Visual Studio Code | My code editor |
| Git | Version control |
| Claude Code | An AI coding assistant that runs in the terminal |
| GitHub | Hosting for my repositories |

## 6. What I Learned Today

1. The basic idea of machine learning: models learn from data.
2. The difference between regression and classification.
3. How linear regression works and how gradient descent reduces error.
4. Basic shell commands for getting around files and folders.
5. What Git is for and its basic workflow.
6. Vectors, linear combinations, span and basis vectors.
7. How matrices represent linear transformations.
8. How clients and servers communicate and how data moves as packets.
9. How to set up the tools needed for the next 45 days.

## 7. Conclusion

Day 1 gave me a first look at the math, the technology and the tools behind the AI Builder Program. The ML lectures showed how models learn from data, the linear algebra sessions introduced vectors and matrices, and the shell and internet sessions covered how developers work and how networks communicate. This sets me up for the more advanced topics coming in the next days.

## 8. Learning Resources

### Machine Learning

- [Stanford CS229 – Lecture 1](https://www.youtube.com/watch?v=jGwO_UgTS7I)
- [Stanford CS229 – Linear Regression and Gradient Descent (Lecture 2)](https://www.youtube.com/watch?v=4b4MUYve_U8)

### Shell and Developer Workflow

- [Missing Semester – Course Overview and Introduction to the Shell](https://www.youtube.com/watch?v=MSgoeuMqUmU)

### Essence of Linear Algebra

- [Chapter 1 – Vectors](https://www.youtube.com/watch?v=fNk_zzaMoSs)
- [Chapter 2 – Linear Combinations, Span and Basis Vectors](https://www.youtube.com/watch?v=k7RM-ot2NWY)
- [Chapter 3 – Linear Transformations and Matrices](https://www.youtube.com/watch?v=kYB8IZa5AuE)

### Internet Fundamentals

- [ByteByteGo – How the Internet Works in 9 Minutes](https://www.youtube.com/watch?v=sMHzfigUxz4)

*End of Day 1 Notes – 45-Day AI Builder Program*
