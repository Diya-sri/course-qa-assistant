"""Generate the sample lecture PDFs used by the demo, tests and evaluation.

The lecture text below is original, written for this project, so the repo contains
no copyrighted course material. Each inner list is one slide (one PDF page): the
first string is the slide title, the rest are bullet points.

Usage:
    pip install reportlab
    python scripts/make_sample_lectures.py data/sample_lectures
"""
import sys
from pathlib import Path

LECTURES = {
    "lecture01_linear_models.pdf": (
        "Lecture 1: Linear Models and Gradient Descent",
        [
            ["Overview",
             "This lecture introduces supervised learning with linear models.",
             "We cover linear regression, the mean squared error loss, the normal equation and gradient descent.",
             "We finish with regularization (ridge and lasso) and logistic regression for classification.",
             "Reading: course notes chapter 2."],
            ["Linear regression",
             "A linear regression model predicts a real-valued target as a weighted sum of the input features plus a bias: y_hat = w^T x + b.",
             "The weights w say how much each feature contributes to the prediction.",
             "We fit the model by minimizing the mean squared error (MSE): the average of the squared differences between predictions and true targets.",
             "Squaring the error penalizes large mistakes much more than small ones, which makes MSE sensitive to outliers.",
             "The MSE loss of a linear model is convex, so any local minimum is the global minimum."],
            ["The normal equation",
             "For linear regression there is a closed-form solution called the normal equation: w = (X^T X)^(-1) X^T y.",
             "It finds the exact minimizer of the MSE in one step, with no learning rate to tune.",
             "Inverting X^T X costs roughly O(d^3) time for d features, so it becomes slow when there are many features.",
             "If features are perfectly correlated, X^T X is singular and cannot be inverted; the pseudo-inverse or regularization fixes this.",
             "For large datasets we usually prefer gradient descent."],
            ["Gradient descent",
             "Gradient descent is an iterative optimizer: it repeatedly moves the parameters a small step in the direction of the negative gradient of the loss.",
             "The update rule is w <- w - eta * grad L(w), where eta is the learning rate.",
             "If the learning rate is too large, the updates overshoot and the loss can diverge; if it is too small, training is very slow.",
             "A common practice is to start with a moderate learning rate and decay it over time with a learning rate schedule.",
             "Scaling the features to similar ranges (standardization) makes gradient descent converge faster."],
            ["Stochastic and mini-batch gradient descent",
             "Batch gradient descent computes the gradient on the entire training set for every update, which is expensive for big data.",
             "Stochastic gradient descent (SGD) estimates the gradient from a single random example, so each update is cheap but noisy.",
             "Mini-batch gradient descent uses a small batch, for example 32 to 256 examples, which balances noise against speed and uses GPUs efficiently.",
             "The noise in SGD can help the optimizer escape shallow local minima and saddle points in non-convex problems.",
             "One full pass over the training data is called an epoch."],
            ["Regularization: ridge and lasso",
             "Regularization adds a penalty on the size of the weights to reduce overfitting.",
             "Ridge regression adds an L2 penalty, lambda times the sum of squared weights, which shrinks all weights toward zero but rarely makes them exactly zero.",
             "Lasso regression adds an L1 penalty, lambda times the sum of absolute weights, which drives some weights exactly to zero and therefore performs feature selection.",
             "Elastic net combines the L1 and L2 penalties.",
             "The regularization strength lambda is a hyperparameter chosen with a validation set or cross-validation."],
            ["Logistic regression",
             "Logistic regression is a linear model for binary classification.",
             "It passes the linear score w^T x + b through the sigmoid function, sigma(z) = 1 / (1 + e^(-z)), to produce a probability between 0 and 1.",
             "It is trained by minimizing the binary cross-entropy (log loss) rather than MSE.",
             "The decision boundary of logistic regression is linear: it is the set of points where w^T x + b = 0.",
             "For more than two classes we use softmax regression, also called multinomial logistic regression."],
            ["Summary",
             "Linear regression minimizes MSE; the normal equation solves it exactly but scales poorly with many features.",
             "Gradient descent and its stochastic and mini-batch variants scale to large data; the learning rate is the key hyperparameter.",
             "Ridge (L2) shrinks weights while lasso (L1) produces sparse weights.",
             "Logistic regression uses the sigmoid and cross-entropy for classification.",
             "Next lecture: neural networks and backpropagation."],
        ],
    ),
    "lecture02_neural_networks.pdf": (
        "Lecture 2: Neural Networks and Backpropagation",
        [
            ["Overview",
             "This lecture moves from linear models to multi-layer neural networks.",
             "Topics: the perceptron, activation functions, multi-layer perceptrons, backpropagation, initialization, optimizers, and regularization with dropout and batch normalization."],
            ["Perceptrons and activation functions",
             "A single neuron computes a weighted sum of its inputs and applies a nonlinear activation function.",
             "The sigmoid activation squashes values to the range 0 to 1; tanh squashes values to the range -1 to 1 and is zero-centered.",
             "ReLU, the rectified linear unit, outputs max(0, z); it is cheap to compute and does not saturate for positive inputs.",
             "A drawback of ReLU is the dying ReLU problem: a neuron whose input is always negative outputs zero and stops learning. Leaky ReLU keeps a small slope for negative inputs to avoid this.",
             "Without nonlinear activations, stacking layers would still produce a linear model."],
            ["Multi-layer perceptrons",
             "A multi-layer perceptron (MLP) stacks fully connected layers: an input layer, one or more hidden layers, and an output layer.",
             "The universal approximation theorem says that an MLP with one hidden layer and enough units can approximate any continuous function on a bounded domain.",
             "In practice deeper networks with fewer units per layer often learn more efficiently than a single very wide layer.",
             "The output layer depends on the task: a linear output for regression, sigmoid for binary classification, and softmax for multi-class classification."],
            ["Forward pass and loss",
             "In the forward pass, each layer computes h = activation(W h_prev + b) using the output of the previous layer.",
             "The final output is compared with the target using a loss function such as cross-entropy for classification or MSE for regression.",
             "The loss averaged over a mini-batch is the quantity that training minimizes.",
             "All intermediate activations from the forward pass are stored because backpropagation needs them."],
            ["Backpropagation",
             "Backpropagation computes the gradient of the loss with respect to every weight by applying the chain rule from the output layer back to the input layer.",
             "Each layer receives the gradient of the loss with respect to its output, multiplies by its local derivative, and passes the result to the previous layer.",
             "Backpropagation costs about the same as a constant number of forward passes, which is what makes training deep networks feasible.",
             "Modern frameworks such as TensorFlow and PyTorch implement backpropagation automatically through automatic differentiation (autodiff).",
             "The gradients are then used by an optimizer such as SGD or Adam to update the weights."],
            ["Vanishing and exploding gradients",
             "In deep networks the gradient is a product of many layer derivatives, so it can shrink toward zero (vanishing gradients) or grow very large (exploding gradients).",
             "Sigmoid and tanh saturate for large inputs, where their derivatives are close to zero, which makes vanishing gradients worse.",
             "Careful weight initialization helps: Xavier (Glorot) initialization suits tanh and sigmoid layers, and He initialization suits ReLU layers.",
             "Gradient clipping limits the norm of the gradient and is a standard fix for exploding gradients, especially in recurrent networks.",
             "Residual connections also help gradients flow through very deep networks."],
            ["Optimizers: momentum and Adam",
             "Momentum keeps a running average of past gradients and moves in that direction, which speeds up progress along consistent directions and damps oscillations.",
             "RMSProp divides the learning rate by a running average of squared gradients, giving each parameter its own effective step size.",
             "Adam combines momentum with RMSProp-style scaling and adds bias correction for the early steps.",
             "Typical Adam defaults are a learning rate of 0.001, beta1 = 0.9 and beta2 = 0.999.",
             "Adam usually converges quickly with little tuning, while well-tuned SGD with momentum sometimes generalizes slightly better."],
            ["Dropout and batch normalization",
             "Dropout randomly sets a fraction of activations to zero during training, for example with probability 0.5, which prevents units from co-adapting and reduces overfitting.",
             "At test time dropout is turned off and activations are scaled so their expected value matches training.",
             "Batch normalization normalizes each feature using the mean and variance of the current mini-batch, then applies a learned scale and shift.",
             "Batch normalization stabilizes training and allows higher learning rates; at inference it uses running averages of the mean and variance instead of batch statistics.",
             "Early stopping, which halts training when validation loss stops improving, is another simple regularizer."],
            ["Summary",
             "Nonlinear activations such as ReLU let stacked layers model nonlinear functions.",
             "Backpropagation applies the chain rule to compute all gradients efficiently.",
             "Good initialization, residual connections and gradient clipping address vanishing and exploding gradients.",
             "Adam is a strong default optimizer; dropout, batch normalization and early stopping help generalization.",
             "Next lecture: attention and transformers."],
        ],
    ),
    "lecture03_transformers.pdf": (
        "Lecture 3: Attention and Transformers",
        [
            ["Overview",
             "This lecture explains why attention replaced recurrence for sequence modeling.",
             "Topics: limits of RNNs, scaled dot-product attention, multi-head attention, positional encodings, the transformer block, encoder and decoder models, pretraining, and retrieval-augmented generation."],
            ["Limits of recurrent networks",
             "Recurrent neural networks (RNNs) process a sequence one token at a time, carrying information forward in a hidden state.",
             "Because each step depends on the previous one, RNN computation cannot be parallelized across the sequence, which makes training slow on long sequences.",
             "Information from early tokens must pass through many steps, so long-range dependencies are hard to learn even with LSTM and GRU gating.",
             "Attention lets every token look directly at every other token in a single step."],
            ["Scaled dot-product attention",
             "Each token is projected into three vectors: a query, a key and a value.",
             "The attention weights are softmax(Q K^T / sqrt(d_k)), and the output is these weights multiplied by the values V.",
             "Dividing by the square root of the key dimension d_k keeps the dot products from growing large, which would push the softmax into regions with tiny gradients.",
             "Self-attention has cost that grows quadratically with sequence length, because every token attends to every other token.",
             "The attention weights can be inspected to see which tokens the model focuses on."],
            ["Multi-head attention",
             "Multi-head attention runs several attention operations in parallel, each with its own learned query, key and value projections.",
             "Different heads can specialize, for example one head tracking syntax and another tracking coreference.",
             "The outputs of all heads are concatenated and passed through a final linear projection.",
             "The original transformer used 8 heads with a model dimension of 512."],
            ["Positional encodings",
             "Self-attention by itself is permutation invariant: it has no notion of word order.",
             "Positional encodings add information about each token's position to its embedding.",
             "The original transformer used fixed sinusoidal positional encodings with sine and cosine functions of different frequencies.",
             "Many later models use learned positional embeddings or relative position methods such as rotary position embeddings (RoPE)."],
            ["The transformer block",
             "A transformer block contains a multi-head self-attention layer followed by a position-wise feed-forward network.",
             "Each sub-layer is wrapped with a residual connection and layer normalization.",
             "The feed-forward network applies the same two-layer MLP independently to every position, usually with a hidden size about four times the model dimension.",
             "Layer normalization normalizes across the features of each token, unlike batch normalization, which normalizes across the batch.",
             "Stacking many identical blocks gives the full encoder or decoder."],
            ["Encoders, decoders and masking",
             "Encoder-only models such as BERT see the whole input in both directions and are used for understanding tasks like classification.",
             "Decoder-only models such as GPT generate text left to right and use a causal mask so that each token can only attend to earlier tokens.",
             "Encoder-decoder models such as T5 use cross-attention, where decoder queries attend to the encoder's outputs, and suit translation and summarization.",
             "During generation, a decoder produces one token at a time and feeds it back as input."],
            ["Pretraining and fine-tuning",
             "BERT is pretrained with masked language modeling: about 15 percent of tokens are masked and the model predicts them.",
             "GPT-style models are pretrained with next-token prediction on large text corpora.",
             "After pretraining, models are adapted to tasks by fine-tuning on labeled data, or steered with prompts and in-context examples.",
             "Parameter-efficient fine-tuning methods such as LoRA train small low-rank update matrices instead of all the weights."],
            ["Retrieval-augmented generation",
             "Language models can state false facts with confidence, which is called hallucination, and they do not know documents they were not trained on.",
             "Retrieval-augmented generation (RAG) first retrieves relevant passages from a document collection and then gives them to the model as context for the answer.",
             "Retrieval usually embeds passages into vectors and finds the nearest neighbors of the question embedding, often combined with keyword search such as BM25.",
             "Citing the retrieved passages lets users check where each answer came from.",
             "Chunk size, the number of retrieved passages and the embedding model all affect answer quality."],
        ],
    ),
    "lecture04_model_evaluation.pdf": (
        "Lecture 4: Model Evaluation and Generalization",
        [
            ["Overview",
             "This lecture covers how to measure whether a model will work on new data.",
             "Topics: train, validation and test splits, overfitting and the bias-variance tradeoff, cross-validation, classification metrics, ROC curves and data leakage."],
            ["Train, validation and test sets",
             "The training set is used to fit the model parameters.",
             "The validation set is used to choose hyperparameters and compare models.",
             "The test set is used only once, at the end, to estimate performance on unseen data; using it for tuning gives an optimistic estimate.",
             "A typical split is 70 percent training, 15 percent validation and 15 percent test, but the right split depends on the dataset size.",
             "For time series, split by time so the model never trains on the future."],
            ["Overfitting and the bias-variance tradeoff",
             "Underfitting happens when a model is too simple to capture the pattern; both training and validation error are high. This is high bias.",
             "Overfitting happens when a model memorizes noise in the training data; training error is low but validation error is high. This is high variance.",
             "Increasing model complexity usually lowers bias and raises variance, so the best model balances the two.",
             "More training data, regularization and simpler models reduce variance.",
             "Learning curves that plot training and validation error against training set size help diagnose which problem you have."],
            ["Cross-validation",
             "In k-fold cross-validation the data is split into k folds; the model is trained k times, each time holding out a different fold for validation.",
             "The k validation scores are averaged, which gives a more reliable estimate than a single split, at k times the training cost.",
             "Common choices are k = 5 or k = 10.",
             "Stratified k-fold keeps the class proportions the same in every fold, which matters for imbalanced data.",
             "Leave-one-out cross-validation uses k equal to the number of examples."],
            ["Classification metrics",
             "Accuracy is the fraction of correct predictions; it can be misleading when classes are imbalanced.",
             "Precision is TP / (TP + FP): of the examples predicted positive, the fraction that are truly positive.",
             "Recall is TP / (TP + FN): of the truly positive examples, the fraction the model found.",
             "The F1 score is the harmonic mean of precision and recall, 2PR / (P + R).",
             "A confusion matrix tabulates true positives, false positives, true negatives and false negatives."],
            ["ROC curves and AUC",
             "Most classifiers output a score, and a threshold turns the score into a label; changing the threshold trades precision against recall.",
             "The ROC curve plots the true positive rate against the false positive rate across all thresholds.",
             "The area under the ROC curve (AUC) is the probability that a random positive example scores higher than a random negative one; 0.5 is chance and 1.0 is perfect.",
             "For highly imbalanced problems the precision-recall curve is often more informative than the ROC curve."],
            ["Data leakage",
             "Data leakage happens when information that would not be available at prediction time gets into training, which inflates evaluation scores.",
             "A common example is fitting a scaler or imputer on the full dataset before splitting; preprocessing must be fit on the training set only.",
             "Duplicate or near-duplicate examples across the train and test sets also cause leakage.",
             "Features that are recorded after the outcome, such as a refund flag when predicting fraud, are another source of leakage.",
             "Using pipelines that bundle preprocessing with the model helps prevent leakage during cross-validation."],
            ["Summary",
             "Keep the test set untouched until the end; tune on a validation set or with cross-validation.",
             "Diagnose underfitting versus overfitting with training and validation error.",
             "Choose metrics that match the problem: precision, recall, F1 and AUC matter when classes are imbalanced.",
             "Fit all preprocessing on training data only to avoid leakage."],
        ],
    ),
}


def build_pdf(path: Path, title: str, slides) -> None:
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    head = ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=22, leading=26, spaceAfter=14)
    sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=11, leading=14, textColor="#555555", spaceAfter=10)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=13, leading=17, leftIndent=14, spaceAfter=7)

    doc = SimpleDocTemplate(str(path), pagesize=landscape(letter), title=title,
                            leftMargin=50, rightMargin=50, topMargin=40, bottomMargin=40)
    story = []
    for i, slide in enumerate(slides):
        slide_title, bullets = slide[0], slide[1:]
        story.append(Paragraph(title, sub))
        story.append(Paragraph(slide_title, head))
        for b in bullets:
            story.append(Paragraph("&bull; " + b.replace("<", "&lt;"), body))
        story.append(Spacer(1, 6))
        if i < len(slides) - 1:
            story.append(PageBreak())
    doc.build(story)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (title, slides) in LECTURES.items():
        build_pdf(out / name, title, slides)
        print(f"wrote {out / name} ({len(slides)} pages)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sample_lectures")
