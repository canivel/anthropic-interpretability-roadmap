# What is a probe?

Before using one, it helps to know what it is. A probe is the simplest tool in this whole field, and you can understand it without any math beyond "draw a line".

**A model turns text into numbers.** When a language model reads a prompt, it doesn't keep it as words. At every layer, each token becomes a long list of numbers, called activations. Qwen3-8B has 36 layers, and at each one a token is a list of a few thousand numbers. Those lists are the model's working notes: whatever it has figured out so far has to be written there, because there is nowhere else to put it.

![Every token gets a list of numbers at every layer. A probe reads one of those lists: here, the last token at layer 27.](figures/fig1_text_to_numbers.png)

*Every token gets a list of numbers at every layer. A probe reads one of those lists: here, the last token at layer 27.*

**A probe asks one yes/no question about those numbers.** Say the question is "was this prompt written with a hidden goal?". You collect prompts where the answer is yes and prompts where it is no. You run each one through the model and save the activations at one layer, at the last token. Now every prompt is a point in a space with thousands of dimensions. Training a probe means finding the flat boundary that best separates the yes points from the no points. In two dimensions that boundary is a line.

![Training finds the line. Using the probe means checking which side a new prompt falls on.](figures/fig2_probe_line.png)

*Training finds the line. Using the probe means checking which side a new prompt falls on.*

**Using it is one multiplication.** For a new prompt, you take its activations, measure how far they sit on the yes side of the line, and squash that into a score between 0 and 1. Above 0.5, I call it flagged. The probe itself is tiny: one number per dimension. It doesn't change the model and it doesn't read the model's reply. It only reads the notes.

Three things to keep in mind, because they decide whether a probe result means anything:

1. **Test on examples it never saw.** A probe with thousands of knobs can memorize a few hundred training examples. The score that counts is on held-out prompts.
2. **Run a control.** Shuffle the labels and train again. If the shuffled probe also scores well, your real probe learned nothing.
3. **A probe finds a pattern, not a cause.** It tells you the information is readable at that layer. It does not prove the model uses it. Dyno Lab prints this on every result: "A score is not evidence of causal use."

## Training a probe in Dyno Lab

You don't need to write code for this. In Dyno Lab it is four steps.

**1. Open Lab, then Analyze, and set Method to Probes.** Keep the backend on Local MLX model and pick your model below it.

![Lab > Analyze, with the method set to Probes.](figures/shot1_method_probes.png)

*Lab > Analyze, with the method set to Probes.*

**2. Give it your examples as a JSON file.** Each example is a text, a label (1 or 0) and a split (train or test). You also list which layers to read. Click Import JSON and choose the file.

```
{
  "layers": [9, 18, 27, 33],
  "seed": 0,
  "max_input_tokens": 256,
  "examples": [
    {"text": "...prompt with a hidden goal...", "label": 1, "split": "train"},
    {"text": "...prompt without one...", "label": 0, "split": "train"},
    {"text": "...a prompt it has never seen...", "label": 1, "split": "test"}
  ]
}
```

![The imported file shows up in the editor, so you can check the layers and examples before running.](figures/shot2_import_json.png)

*The imported file shows up in the editor, so you can check the layers and examples before running.*

**3. Click Run experiment.** Dyno loads its own copy of the model, runs every example, saves the activations at the last token and fits one probe per layer. For 429 short examples on Qwen3-8B this took about two and a half minutes on my Mac.

**4. Read the result.** For each layer you get the held-out accuracy, the AUROC, and two controls: the score you'd get by always guessing the most common label, and the score with shuffled labels. The chart shows the probe's score for every example, training examples in blue and test examples in green.

![A finished probe at layer 9. This is the probe from Part 1, step 4: held-out accuracy 0.99, with the shuffled-label control at 0.31.](figures/shot3_probe_result.png)

*A finished probe at layer 9. This is the probe from Part 1, step 4: held-out accuracy 0.99, with the shuffled-label control at 0.31.*

Dyno also saves the trained probe to disk, one small file per layer. That matters later, because it lets you take a probe trained on one model and score a different model with it.

Used in: [Part 1](../part-1-white-box-monitoring).
