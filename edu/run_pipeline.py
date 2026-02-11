import json
from pipeline import quick_train

# 데이터 로드
# with open("data/dialogues.json", "r", encoding="utf-8") as f:
#     dialogue_logs = json.load(f)

# with open("data/scores.json", "r", encoding="utf-8") as f:
#     benchmark_scores = json.load(f)

dialogue_logs =  [
    [
      {
        "sender": "T",
        "receiver": "S",
        "content": "Sure! When approaching this creative task, think about the different emotions you want to express and how colors and textures can help convey them. Here’s a step-by-step guide to help you plan your art activity:\n\n1. **Choose Your Emotions:**\n   - Pick two emotions you want to represent. For example, you could choose happiness and calm.\n\n2. **Select Colors:**\n   - For happiness, you might use bright, warm colors like yellow or orange.\n   - For calmness, cool colors like blue or green might work well.\n\n3. **Decide on Materials:**\n   - Use paints, crayons, or colored paper to showcase your chosen colors.\n   - Include materials with different textures, like cotton balls for softness or sand for a rough feel.\n\n4. **Create Textures and Shapes:**\n   - To represent happiness, you might draw or cut out shapes like suns or stars, using materials that have a bumpy or shiny texture.\n   - For calmness, you might create smooth waves or gentle clouds, using soft, flowing materials.\n\n5. **Arrange Your Artwork:**\n   - Place the two parts side by side. This way, viewers can easily compare the emotions.\n   - Consider blending the edges where the two emotions meet to show how they can coexist.\n\n6. **Reflect on Your Emotions:**\n   - Decide which emotion you value more in your daily life and why. Maybe you value calmness because it helps you focus.\n   - Think of a simple way to bring more of this emotion into your environment, like playing soft music to promote calmness.\n\nRemember, there are no wrong answers in art! Your personal expression is what matters most. Enjoy the process of creating and sharing your emotions through your artwork!",
        "timestep": 0,
        "metadata": {
          "type": "task_introduction"
        }
      },
      {
        "sender": "S",
        "receiver": "R",
        "content": "As a young artist in a kindergarten art class, I would choose to create a piece of art that expresses the emotions of excitement and tranquility. Here's how I would plan and execute this activity:\n\n1. **Choose Your Emotions:**\n   - I have chosen excitement and tranquility because they are two contrasting emotions that I often experience and can explore through art.\n\n2. **Select Colors:**\n   - For excitement, I would use bright, energetic colors like red and orange. These colors are vivid and can capture the lively feeling of excitement.\n   - For tranquility, I would select soothing colors like light blue and soft green. These colors are calming and can represent peace and stillness.\n\n3. **Decide on Materials:**\n   - I would use paints and colored construction paper to effectively showcase the chosen colors.\n   - To add texture, I would include materials like sequins or glitter for excitement, as they reflect light and add sparkle. For tranquility, I might use cotton balls or tissue paper for a soft, gentle texture.\n\n4. **Create Textures and Shapes:**\n   - For excitement, I would create zigzag patterns and star shapes using the sequins and glitter. The sharp, dynamic shapes can mimic the burst of excitement.\n   - For tranquility, I would form smooth, flowing waves and cloud shapes with the cotton balls and tissue paper. These shapes and textures convey a sense of calm and smoothness.\n\n5. **Arrange Your Artwork:**\n   - I would place the excitement section on one side of the paper and the tranquility section on the other. To create a sense of interaction between the emotions, I would blend the edges where they meet with a gradient of colors, showing how they can transition into one another.\n\n6. **Reflect on Your Emotions:**\n   - I value tranquility more in my daily life because it helps me relax and focus, especially during busy times.\n   - To bring more tranquility into my environment, I might try incorporating soft music or nature sounds in the classroom or at home. This can create a calming atmosphere and help maintain a peaceful mindset.\n\nBy choosing these colors, materials, and textures, I can effectively express the emotions of excitement and tranquility. My artwork will allow viewers to compare and feel the contrast and coexistence of both emotions, while also reflecting on the importance of tranquility in my life.",
        "timestep": 1,
        "metadata": {
          "type": "solution_attempt",
          "attempt_number": 1
        }
      },
      {
        "sender": "R",
        "receiver": "S",
        "content": "Your answer does a great job of clearly outlining the steps you would take to express excitement and tranquility through color, texture, and shape, and you provided thoughtful reasons for your choices. However, you can improve by further explaining how the arrangement of textures and colors can create a transition between the two emotions, as this could make your artwork more dynamic. Keep exploring different ways to visually connect emotions, and remember to express your personal connection to the emotions even more deeply in your reflection. You're on the right track, so keep practicing and refining your ideas!",
        "timestep": 2,
        "metadata": {
          "type": "review",
          "score": 3.2,
          "band": "3-4",
          "is_correct": False
        }
      },
      {
        "sender": "T",
        "receiver": "S",
        "content": "Great effort in exploring the emotions of excitement and tranquility! To enhance your reflection, consider adding more personal examples or experiences that highlight why tranquility is important to you. Also, make sure your explanation of how to bring more tranquility into your environment is specific and feasible in a classroom or home setting. Keep going, you're on the right track!",
        "timestep": 3,
        "metadata": {
          "type": "hint"
        }
      },
      {
        "sender": "S",
        "receiver": "R",
        "content": "As a young artist in a kindergarten art class, I would choose to create a piece of art that expresses the emotions of excitement and tranquility. Here's how I would plan and execute this activity:\n\n1. **Choose Your Emotions:**\n   - I have chosen excitement and tranquility because they are two contrasting emotions that I often experience and can explore through art. Excitement is energetic and lively, while tranquility is calm and peaceful.\n\n2. **Select Colors:**\n   - For excitement, I would use bright, energetic colors like red and orange. These colors are vivid and can capture the lively feeling of excitement.\n   - For tranquility, I would select soothing colors like light blue and soft green. These colors are calming and can represent peace and stillness.\n\n3. **Decide on Materials:**\n   - I would use paints and colored construction paper to effectively showcase the chosen colors.\n   - To add texture, I would include materials like sequins or glitter for excitement, as they reflect light and add sparkle. For tranquility, I might use cotton balls or tissue paper for a soft, gentle texture.\n\n4. **Create Textures and Shapes:**\n   - For excitement, I would create zigzag patterns and star shapes using the sequins and glitter. The sharp, dynamic shapes can mimic the burst of excitement.\n   - For tranquility, I would form smooth, flowing waves and cloud shapes with the cotton balls and tissue paper. These shapes and textures convey a sense of calm and smoothness.\n\n5. **Arrange Your Artwork:**\n   - I would place the excitement section on one side of the paper and the tranquility section on the other. To create a transition between the emotions, I would blend the edges where they meet with a gradient of colors, slowly transitioning from the vibrant reds and oranges into the calming blues and greens. This blending can symbolize how one can move from an excited state to a tranquil one, showing the dynamic relationship between the two emotions.\n\n6. **Reflect on Your Emotions:**\n   - I value tranquility more in my daily life because it helps me relax and focus, especially during busy times. For example, when I feel overwhelmed by noise or activity, finding a quiet corner to draw or listen to gentle music helps me regain my calm.\n   - To bring more tranquility into my environment, I might try incorporating soft music or nature sounds in the classroom or at home. Specifically, playing calming music during quiet time or using a small indoor fountain to mimic the sound of flowing water can create a soothing atmosphere, encouraging everyone to relax and breathe more easily.\n\nBy choosing these colors, materials, and textures, I can effectively express the emotions of excitement and tranquility. My artwork will allow viewers to compare and feel the contrast and coexistence of both emotions, while also reflecting on the importance of tranquility in my life. By integrating personal experiences and practical ways to enhance tranquility, I can create a more meaningful and relatable reflection.",
        "timestep": 4,
        "metadata": {
          "type": "solution_attempt",
          "attempt_number": 2 
        }
      },
      {
        "sender": "R",
        "receiver": "S",
        "content": "You did a great job selecting contrasting emotions and thoughtfully incorporating colors, textures, and shapes to convey excitement and tranquility. Your arrangement of the artwork using a gradient transition was a creative touch, showing how emotions can shift from one to the other. To improve, try to expand more on the personal reflection section and detail how tranquility influences your interactions and routines. Keep experimenting with your artistic expressions, and your ability to convey emotions through art will continue to grow!",
        "timestep": 5,
        "metadata": {
          "type": "review",
          "score": 3.7,
          "band": "3-4",
          "is_correct": False
        }
      },
      {
        "sender": "T",
        "receiver": "S",
        "content": "Your response is well-organized and creatively explores the emotions through color and texture. However, try to focus more on how the materials specifically contribute to expressing each emotion. Consider explaining why certain textures or shapes might evoke feelings of excitement or tranquility in others, not just yourself. Keep up the great work!",
        "timestep": 6,
        "metadata": {
          "type": "hint"
        }
      },
      {
        "sender": "S",
        "receiver": "R",
        "content": "As a young artist in a kindergarten art class, I would choose to create a piece of art that expresses the emotions of excitement and tranquility. Here's how I would plan and execute this activity:\n\n1. **Choose Your Emotions:**\n   - I have chosen excitement and tranquility because they are two contrasting emotions that I often experience and can explore through art. Excitement is energetic and lively, while tranquility is calm and peaceful.\n\n2. **Select Colors:**\n   - For excitement, I would use bright, energetic colors like red and orange. These colors are vivid and can capture the lively feeling of excitement.\n   - For tranquility, I would select soothing colors like light blue and soft green. These colors are calming and can represent peace and stillness.\n\n3. **Decide on Materials:**\n   - I would use paints and colored construction paper to effectively showcase the chosen colors.\n   - To add texture, I would include materials like sequins or glitter for excitement, as they reflect light and add sparkle, mimicking the feeling of energy and movement. For tranquility, I might use cotton balls or tissue paper for a soft, gentle texture, evoking a sense of softness and calm.\n\n4. **Create Textures and Shapes:**\n   - For excitement, I would create zigzag patterns and star shapes using the sequins and glitter. The sharp, dynamic shapes can mimic the burst of excitement, resembling fireworks or sparkling lights.\n   - For tranquility, I would form smooth, flowing waves and cloud shapes with the cotton balls and tissue paper. These shapes and textures convey a sense of calm and smoothness, similar to a gentle breeze or a quiet stream.\n\n5. **Arrange Your Artwork:**\n   - I would place the excitement section on one side of the paper and the tranquility section on the other. To create a transition between the emotions, I would blend the edges where they meet with a gradient of colors, slowly transitioning from the vibrant reds and oranges into the calming blues and greens. This blending can symbolize how one can move from an excited state to a tranquil one, showing the dynamic relationship between the two emotions.\n\n6. **Reflect on Your Emotions:**\n   - I value tranquility more in my daily life because it helps me relax and focus, especially during busy times. Tranquility allows me to be more patient and thoughtful, positively influencing my interactions with others by creating a peaceful environment around me. When I feel overwhelmed by noise or activity, finding a quiet corner to draw or listen to gentle music helps me regain my calm.\n   - To bring more tranquility into my environment, I might try incorporating soft music or nature sounds in the classroom or at home. Specifically, playing calming music during quiet time or using a small indoor fountain to mimic the sound of flowing water can create a soothing atmosphere, encouraging everyone to relax and breathe more easily.\n\nBy choosing these colors, materials, and textures, I can effectively express the emotions of excitement and tranquility. My artwork will allow viewers to compare and feel the contrast and coexistence of both emotions. The use of specific textures and shapes helps evoke these feelings in others, making the artwork more relatable. By integrating personal experiences and practical ways to enhance tranquility, I can create a more meaningful and relatable reflection for myself and those around me.",
        "timestep": 7,
        "metadata": {
          "type": "solution_attempt",
          "attempt_number": 3
        }
      },
      {
        "sender": "R",
        "receiver": "S",
        "content": "Your answer does a great job of clearly outlining the steps of your art activity, and you thoughtfully selected colors and textures to represent each emotion. However, to improve, try to provide more detailed reasoning for your choices, such as why specific shapes and materials evoke certain feelings. Additionally, ensure your reflection on personal experiences and the value of tranquility is closely linked to the art activity itself. Keep practicing, as your creativity and attention to detail will only enhance your future projects!",
        "timestep": 8,
        "metadata": {
          "type": "review",
          "score": 3.8,
          "band": "3-4",
          "is_correct": False
        }
      },
      {
        "sender": "T",
        "receiver": "S",
        "content": "Focus on simplifying your reflection section to be more concise and directly connected to the art activity. Consider emphasizing why you value tranquility briefly and how incorporating it into your environment enhances your daily experiences. This will make your response more focused and clear.",
        "timestep": 9,
        "metadata": {
          "type": "hint"
        }
      },
      {
        "sender": "S",
        "receiver": "R",
        "content": "As a young artist in a kindergarten art class, I would choose to create a piece of art that expresses the emotions of excitement and tranquility. Here's how I would plan and execute this activity:\n\n1. **Choose Your Emotions:**\n   - I have chosen excitement and tranquility because they are two contrasting emotions that I often experience. Excitement is energetic and lively, while tranquility is calm and peaceful.\n\n2. **Select Colors:**\n   - For excitement, I would use bright colors like red and orange. These colors are vivid and can capture the lively feeling of excitement.\n   - For tranquility, I would select soothing colors like light blue and soft green. These colors are calming and can represent peace and stillness.\n\n3. **Decide on Materials:**\n   - I would use paints and colored construction paper to showcase the chosen colors.\n   - To add texture, I would include materials like sequins and glitter for excitement, as they add sparkle and mimic energy. For tranquility, I might use cotton balls or tissue paper for a soft texture, evoking calmness.\n\n4. **Create Textures and Shapes:**\n   - For excitement, I would create zigzag patterns and star shapes using the sequins and glitter. These sharp, dynamic shapes can mimic bursts of excitement.\n   - For tranquility, I would form smooth, flowing waves and cloud shapes with the cotton balls and tissue paper. These convey a sense of calm similar to a gentle breeze.\n\n5. **Arrange Your Artwork:**\n   - I would place the excitement section on one side of the paper and the tranquility section on the other. To create a transition between the emotions, I would blend the edges where they meet with a gradient of colors, symbolizing the movement from excitement to tranquility.\n\n6. **Reflect on Your Emotions:**\n   - I value tranquility more in my daily life because it helps me relax and focus, especially during busy times. Tranquility allows me to be more patient and thoughtful, creating a peaceful environment around me. \n   - To bring more tranquility into my environment, I might incorporate soft music or nature sounds in the classroom or at home, like playing calming music during quiet time, to create a soothing atmosphere and encourage relaxation.\n\nBy choosing these colors, materials, and textures, I can effectively express the emotions of excitement and tranquility. My artwork will allow viewers to compare the contrast and coexistence of both emotions. The use of specific textures and shapes helps evoke these feelings, making the artwork more relatable. Integrating personal experiences and practical ways to enhance tranquility creates a more meaningful reflection for myself and others.",
        "timestep": 10,
        "metadata": {
          "type": "solution_attempt",
          "attempt_number": 4
        }
      },
      {
        "sender": "R",
        "receiver": "S",
        "content": "You did a great job selecting contrasting emotions and thoughtfully choosing colors and materials that represent excitement and tranquility. Your use of textures and shapes to convey these emotions is creative and well-explained. However, to improve, consider linking the reflection more closely to the art activity by explaining how the chosen colors and textures specifically relate to your personal experiences with these emotions. Keep experimenting with different materials and techniques to express emotions, and try again to deepen your reflection on how art can influence your daily life. You're on the right track, and with some adjustments, your artwork will be even more impactful!",
        "timestep": 11,
        "metadata": {
          "type": "review",
          "score": 3.4,
          "band": "3-4",
          "is_correct": False
        }
      },
      {
        "sender": "C",
        "receiver": "T",
        "content": "TERMINATED: Max iterations or no progress. Final score: 3.4/10",
        "timestep": 12,
        "metadata": {
          "type": "termination",
          "reason": "max_iterations"
        }
      }
    ]]
benchmark_scores = [
    0.33999999999999997
  ]
# 파이프라인 실행
pipeline = quick_train(
    dialogue_logs=dialogue_logs,
    benchmark_scores=benchmark_scores,
    gamma=1.0,
    motif_k=4
)

# 리포트 출력
report = pipeline.get_pipeline_report()
print(json.dumps(report, indent=2))
