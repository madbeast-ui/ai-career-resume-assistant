import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import services
import rag_engine

class CoreTests(unittest.TestCase):
    def test_chunks(self):
        self.assertEqual(rag_engine.make_chunks('Python\n\nPractice loops.'), ['Python\n\nPractice loops.'])
    def test_threshold(self):
        self.assertEqual(rag_engine.select_indices(np.array([.1,.39])), [])
        self.assertEqual(rag_engine.select_indices(np.array([.5,.9,.4,.8])), [1,3,0])
    def test_no_api_on_irrelevant(self):
        class Model:
            def encode(self,*args,**kwargs): return np.array([[1.,0.]])
        with patch.object(rag_engine,'load_index',return_value=(Model(),['sample'],np.array([[0.,1.]]))), patch.object(rag_engine,'complete') as call:
            self.assertEqual(rag_engine.answer_question('question'),(rag_engine.INSUFFICIENT_INFO,[]))
            call.assert_not_called()
    def test_invalid_pdf(self):
        with self.assertRaises(ValueError): services.extract_resume(b'not a pdf')
    def test_blank_pdf(self):
        from pypdf import PdfWriter
        from io import BytesIO
        writer=PdfWriter(); writer.add_blank_page(width=100,height=100); buf=BytesIO(); writer.write(buf)
        with self.assertRaises(ValueError): services.extract_resume(buf.getvalue())
    def test_missing_job(self):
        with self.assertRaises(ValueError): services.analyze_resume('Learning roadmap','Python')
    def test_analysis_prompt(self):
        with patch.object(services,'complete',return_value='report') as call:
            self.assertEqual(services.analyze_resume('Resume review','Python'),'report')
            self.assertIn('Never invent',call.call_args.args[0])
            self.assertIn('Python',call.call_args.args[1])

if __name__=='__main__': unittest.main()
