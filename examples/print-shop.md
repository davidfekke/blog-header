I pictured a miniature print shop tucked into the hinge of my laptop. It has two people working in it. A writer reads the article, imagines one scene, and passes a tiny sheet to a printmaker. The printmaker rolls out a colorful paper landscape that tumbles down over the keys. That is a good picture of what is happening on my Mac.

I started by asking an image model to illustrate my blog. I handed it a title and the same paragraph of creative direction on every run. The first image was beautiful. By the tenth one I could have swapped the pictures between articles and never noticed. The problem was my instruction. It named the same futuristic city every time, even when the subject was a small aircraft or a programming language.

What finally helped was splitting the process into two jobs. First a local language model reads the headline and article, and suggests an editorial illustration. It has a simple assignment. Find the most interesting visual idea, choose a medium, and write one short paragraph that describes what a reader should see. An image model takes over from there. The program even uses the very same language model again to prepare the description in the form the painter needs.

The project turned into a command line utility written in Rust. On a train without an internet connection, I can point it at a Markdown file and watch the artwork emerge without sending my draft to anyone. It gives me a seed that I can write down, which is handy if I find a picture I like and want to recreate it.

For an editor who wants to see the idea before paying for a full render in time, the utility can stop after producing the description. I can make a change to the lighting, bring the subject closer, or choose a more playful medium. Then I can ask the same tool to render the edited version directly.

My favorite discovery is the creative freedom of using the small tools I already have. A whole print workshop now fits on my desk. The two artists are a good way to picture its workings, especially with a carved linoleum block, a red rubber roller, the grain of uncoated ivory paper and a sweeping blue landscape spilling across a silver laptop.
