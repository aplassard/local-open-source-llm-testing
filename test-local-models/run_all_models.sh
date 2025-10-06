for model in $(ls ~/.ollama/models/manifests/hf.co/mradermacher/gpt-oss-20b-GGUF)
do 
	echo $model
	uv run python evaluate_model.py --engine ollama --model-id hf.co/mradermacher/gpt-oss-20b-GGUF:${model} --tasks-file ./task_test.txt --max-new-tokens 10240 --repeat 3 --pretty
done 

